package require PWI_Glyph 2

# Split the reservoir circle into four arcs matching the footprint:
#   LE arc   54   centred on the upstream side
#   flank    198
#   TE arc   54   centred on the downstream side
#   flank    198
#
# Arcs are sized in proportion to their point counts, so the spacing is
# even round the circle. That gives 38.57 deg for each 54-point arc and
# 141.43 deg for each flank. The short arcs are centred on the streamwise
# direction, so the grid lines from the footprint corners run straight
# down the hole instead of twisting.
#
# The circle is found automatically: a closed connector of radius D/2.
# Set CIRCLE to a connector name to skip the search.

set D      0.00775
set N_END  54
set N_FL   198
set CIRCLE ""

set NSAMP  2000

# ----------------------------------------------------------------------
# vector helpers
# ----------------------------------------------------------------------

proc vsub {a b} {
    list [expr {[lindex $a 0]-[lindex $b 0]}] \
         [expr {[lindex $a 1]-[lindex $b 1]}] \
         [expr {[lindex $a 2]-[lindex $b 2]}]
}
proc vadd {a b} {
    list [expr {[lindex $a 0]+[lindex $b 0]}] \
         [expr {[lindex $a 1]+[lindex $b 1]}] \
         [expr {[lindex $a 2]+[lindex $b 2]}]
}
proc vscale {a s} {
    list [expr {[lindex $a 0]*$s}] [expr {[lindex $a 1]*$s}] \
         [expr {[lindex $a 2]*$s}]
}
proc vdot {a b} {
    expr {[lindex $a 0]*[lindex $b 0] + [lindex $a 1]*[lindex $b 1] \
          + [lindex $a 2]*[lindex $b 2]}
}
proc vcross {a b} {
    lassign $a ax ay az
    lassign $b bx by bz
    list [expr {$ay*$bz-$az*$by}] [expr {$az*$bx-$ax*$bz}] \
         [expr {$ax*$by-$ay*$bx}]
}
proc vnorm {a} { expr {sqrt([vdot $a $a])} }
proc vunit {a} { vscale $a [expr {1.0/[vnorm $a]}] }

# ----------------------------------------------------------------------
# find the circle
# ----------------------------------------------------------------------

proc centroidOf {con} {
    set c {0.0 0.0 0.0}
    for {set i 0} {$i < 200} {incr i} {
        set c [vadd $c [$con getXYZ -arc [expr {double($i)/200.0}]]]
    }
    return [vscale $c [expr {1.0/200.0}]]
}

set circle ""
if {$CIRCLE ne ""} {
    set circle [pw::GridEntity getByName $CIRCLE]
} else {
    set R0 [expr {0.5*$D}]
    foreach con [pw::Grid getAll -type pw::Connector] {
        set p0 [$con getXYZ -arc 0.0]
        set p1 [$con getXYZ -arc 1.0]
        if {[vnorm [vsub $p0 $p1]] > 1e-8} { continue }
        set c [centroidOf $con]
        set rmin 1e30 ; set rmax 0.0
        for {set i 0} {$i < 72} {incr i} {
            set r [vnorm [vsub [$con getXYZ -arc [expr {double($i)/72.0}]] $c]]
            if {$r < $rmin} { set rmin $r }
            if {$r > $rmax} { set rmax $r }
        }
        if {abs($rmin-$R0) < 0.1*$R0 && abs($rmax-$R0) < 0.1*$R0} {
            set circle $con
            puts "found circle: [$con getName]  radius [format %.6f $rmin]-[format %.6f $rmax]"
            break
        }
    }
}
if {$circle eq ""} {
    puts "ERROR: no closed connector of radius D/2 found - set CIRCLE by name"
    return
}

# ----------------------------------------------------------------------
# local frame on the circle
#   e1 = downstream (global +x projected into the circle plane)
#   e2 = spanwise, completing the frame
# ----------------------------------------------------------------------

set cen [centroidOf $circle]
set pa  [$circle getXYZ -arc 0.0]
set pb  [$circle getXYZ -arc 0.25]
set nrm [vunit [vcross [vsub $pa $cen] [vsub $pb $cen]]]

set xhat {1.0 0.0 0.0}
set e1 [vunit [vsub $xhat [vscale $nrm [vdot $xhat $nrm]]]]
set e2 [vcross $nrm $e1]
set R  [vnorm [vsub $pa $cen]]

puts "centre $cen"
puts "normal $nrm"
puts "downstream in plane $e1"

# ----------------------------------------------------------------------
# target corner points
# ----------------------------------------------------------------------

set pi [expr {acos(-1.0)}]
set half [expr {0.5 * 2.0*$pi * double($N_END) / double(2*$N_END + 2*$N_FL)}]
puts [format "short arcs %.2f deg, flanks %.2f deg" \
    [expr {2.0*$half*180.0/$pi}] [expr {180.0 - 2.0*$half*180.0/$pi}]]

set targets {}
foreach a [list $half [expr {-$half}] \
                [expr {$pi-$half}] [expr {$pi+$half}]] {
    set p [vadd $cen [vadd [vscale $e1 [expr {$R*cos($a)}]] \
                           [vscale $e2 [expr {$R*sin($a)}]]]]
    lappend targets $p
}

# ----------------------------------------------------------------------
# nearest parameter on the connector to each target
# split takes curve parameter, so search in -parameter space
# ----------------------------------------------------------------------

proc nearestParam {con p n} {
    set best 1e30 ; set bt 0.0
    for {set i 0} {$i <= $n} {incr i} {
        set t [expr {double($i)/$n}]
        set d [vnorm [vsub [$con getXYZ -parameter $t] $p]]
        if {$d < $best} { set best $d ; set bt $t }
    }
    set lo [expr {max(0.0, $bt - 1.0/$n)}]
    set hi [expr {min(1.0, $bt + 1.0/$n)}]
    for {set k 0} {$k < 60} {incr k} {
        set m1 [expr {$lo + ($hi-$lo)/3.0}]
        set m2 [expr {$hi - ($hi-$lo)/3.0}]
        if {[vnorm [vsub [$con getXYZ -parameter $m1] $p]] < \
            [vnorm [vsub [$con getXYZ -parameter $m2] $p]]} {
            set hi $m2
        } else {
            set lo $m1
        }
    }
    return [expr {0.5*($lo+$hi)}]
}

set params {}
foreach p $targets {
    set t [nearestParam $circle $p $NSAMP]
    if {$t < 1e-6 || $t > 1.0-1e-6} {
        puts "  a corner falls on the seam already - no split needed there"
        continue
    }
    lappend params $t
}
set params [lsort -real $params]
puts "split parameters: $params"

set seam [$circle getXYZ -arc 0.0]

if {[catch {$circle split $params} pieces]} {
    puts "split FAILED: $pieces"
    return
}
puts "split into [llength $pieces] pieces"

# ----------------------------------------------------------------------
# classify each piece by the angle of its midpoint, then dimension
# ----------------------------------------------------------------------

proc angleOf {p cen e1 e2} {
    set v [vsub $p $cen]
    return [expr {atan2([vdot $v $e2], [vdot $v $e1])}]
}

proc classOf {con cen e1 e2 half} {
    set a [angleOf [$con getXYZ -arc 0.5] $cen $e1 $e2]
    set pi [expr {acos(-1.0)}]
    if {abs($a) < $half} { return TE }
    if {abs($a) > $pi - $half} { return LE }
    if {$a > 0} { return FL+ }
    return FL-
}

# a closed connector split n times gives n+1 pieces; the two pieces
# either side of the old seam belong to the same arc and must be joined
if {[llength $pieces] == 5} {
    set pair {}
    foreach pc $pieces {
        foreach s {0.0 1.0} {
            if {[vnorm [vsub [$pc getXYZ -arc $s] $seam]] < 1e-9} {
                lappend pair $pc
            }
        }
    }
    set pair [lsort -unique $pair]
    set nms {}
    foreach c $pair { lappend nms [$c getName] }
    puts "seam pieces: $nms"
    if {[llength $pair] == 2 && ![catch {pw::Connector join $pair} joined]} {
        set keep {}
        foreach c $pieces {
            if {[lsearch -exact $pair $c] < 0} { lappend keep $c }
        }
        set pieces [concat $keep $joined]
        puts "joined seam pieces"
    } else {
        puts "could not join automatically - join those two by hand,"
        puts "then dimension the result to match its class below"
    }
}

foreach pc $pieces {
    if {![$pc isOfType pw::Connector]} { continue }
    set cls [classOf $pc $cen $e1 $e2 $half]
    set n [expr {($cls eq "LE" || $cls eq "TE") ? $N_END : $N_FL}]
    $pc setDimension $n
    puts [format "  %-22s %-4s dimension %d  length %.6f" \
        [$pc getName] $cls $n [$pc getLength -arc 1.0]]
}
puts "done"
