package require PWI_Glyph 2

# Rebuild the reservoir and junction circles with their four corners at
# the same angular positions as the footprint corners, measured about the
# hole axis.
#
# Why: if the circle corners sit at different angles from the footprint
# corners, each diffuser side face twists along its length, and that twist
# shows up as skew spread across the whole face that no smoothing can
# remove. Aligning the corners removes the twist.
#
# DRY_RUN 1  prints footprint corner angles next to the current circle
#            corner angles, and changes nothing
# DRY_RUN 0  creates res-1..4 and jnc-1..4. Delete the old arcs by hand
#            once you have checked the new ones.
#
# Each new arc takes the dimension of the footprint segment joining the
# same two corners.

set DRY_RUN 0

set RES_ARCS  {con-9-split-1 con-9-split-2 con-9-split-3 con-9-split-4}
set JUNC_ARCS {junc-1 junc-2 junc-3 junc-4}
set FOOT      {con-5-split-1 con-5-split-2 con-5-split-3 con-5-split-4}

set NSAMP 200

# ----------------------------------------------------------------------

proc vsub {a b} { list [expr {[lindex $a 0]-[lindex $b 0]}] \
    [expr {[lindex $a 1]-[lindex $b 1]}] [expr {[lindex $a 2]-[lindex $b 2]}] }
proc vadd {a b} { list [expr {[lindex $a 0]+[lindex $b 0]}] \
    [expr {[lindex $a 1]+[lindex $b 1]}] [expr {[lindex $a 2]+[lindex $b 2]}] }
proc vscale {a s} { list [expr {[lindex $a 0]*$s}] \
    [expr {[lindex $a 1]*$s}] [expr {[lindex $a 2]*$s}] }
proc vdot {a b} { expr {[lindex $a 0]*[lindex $b 0] + \
    [lindex $a 1]*[lindex $b 1] + [lindex $a 2]*[lindex $b 2]} }
proc vcross {a b} {
    lassign $a ax ay az ; lassign $b bx by bz
    list [expr {$ay*$bz-$az*$by}] [expr {$az*$bx-$ax*$bz}] [expr {$ax*$by-$ay*$bx}]
}
proc vnorm {a} { expr {sqrt([vdot $a $a])} }
proc vunit {a} { vscale $a [expr {1.0/[vnorm $a]}] }

proc getCons {names} {
    set out {}
    foreach nm $names {
        set c [pw::GridEntity getByName $nm]
        if {$c == ""} { error "connector '$nm' not found - edit the name lists" }
        lappend out $c
    }
    return $out
}

proc centreOf {cons} {
    set c {0.0 0.0 0.0} ; set n 0
    foreach k $cons {
        for {set i 0} {$i < 50} {incr i} {
            set c [vadd $c [$k getXYZ -arc [expr {double($i)/50.0}]]]
            incr n
        }
    }
    return [vscale $c [expr {1.0/$n}]]
}

proc uniqueEnds {cons} {
    set pts {}
    foreach k $cons {
        foreach s {0.0 1.0} {
            set p [$k getXYZ -arc $s]
            set dup 0
            foreach q $pts { if {[vnorm [vsub $p $q]] < 1e-8} { set dup 1 ; break } }
            if {!$dup} { lappend pts $p }
        }
    }
    return $pts
}

set pi [expr {acos(-1.0)}]

# ----------------------------------------------------------------------
# frame
# ----------------------------------------------------------------------

set res  [getCons $RES_ARCS]
set junc [getCons $JUNC_ARCS]
set foot [getCons $FOOT]

set rc [centreOf $res]
set jc [centreOf $junc]
set pa [[lindex $res 0] getXYZ -arc 0.0]
set pb [[lindex $res 1] getXYZ -arc 0.5]
set axis [vunit [vcross [vsub $pa $rc] [vsub $pb $rc]]]
if {[lindex $axis 2] < 0.0} { set axis [vscale $axis -1.0] }
set R [vnorm [vsub $pa $rc]]
set off [vscale $axis [vdot [vsub $jc $rc] $axis]]

set xhat {1.0 0.0 0.0}
set e1 [vunit [vsub $xhat [vscale $axis [vdot $xhat $axis]]]]
set e2 [vcross $axis $e1]

proc angleAbout {p c axis e1 e2} {
    set v [vsub $p $c]
    set v [vsub $v [vscale $axis [vdot $v $axis]]]
    return [expr {atan2([vdot $v $e2], [vdot $v $e1])}]
}

puts [format "radius %.6f   metering length %.6f" $R [vnorm $off]]

# ----------------------------------------------------------------------
# angles
# ----------------------------------------------------------------------

set fc [uniqueEnds $foot]
if {[llength $fc] != 4} {
    puts "ERROR: expected 4 footprint corners, found [llength $fc]"
    return
}

set fang {}
foreach p $fc { lappend fang [list [angleAbout $p $rc $axis $e1 $e2] $p] }
set fang [lsort -real -index 0 $fang]

set cang {}
foreach p [uniqueEnds $res] { lappend cang [angleAbout $p $rc $axis $e1 $e2] }
set cang [lsort -real $cang]

puts "footprint corners (deg about the hole axis, 0 = downstream):"
foreach f $fang { puts [format "   %8.2f" [expr {[lindex $f 0]*180.0/$pi}]] }
puts "current circle corners:"
foreach a $cang { puts [format "   %8.2f" [expr {$a*180.0/$pi}]] }

if {$DRY_RUN} {
    puts "dry run - nothing created. Set DRY_RUN 0 to build the new arcs."
    return
}

# ----------------------------------------------------------------------
# build the new arcs
# ----------------------------------------------------------------------

proc segDim {foot p q} {
    foreach k $foot {
        set a [$k getXYZ -arc 0.0] ; set b [$k getXYZ -arc 1.0]
        if {([vnorm [vsub $a $p]] < 1e-8 && [vnorm [vsub $b $q]] < 1e-8) ||
            ([vnorm [vsub $a $q]] < 1e-8 && [vnorm [vsub $b $p]] < 1e-8)} {
            return [$k getDimension]
        }
    }
    return 0
}

proc makeArc {c R e1 e2 a0 a1 n name dim} {
    set seg [pw::SegmentSpline create]
    for {set k 0} {$k <= $n} {incr k} {
        set a [expr {$a0 + ($a1 - $a0) * double($k) / $n}]
        $seg addPoint [vadd $c [vadd [vscale $e1 [expr {$R*cos($a)}]] \
                                     [vscale $e2 [expr {$R*sin($a)}]]]]
    }
    $seg setSlope Free
    set con [pw::Connector create]
    $con addSegment $seg
    $con setName $name
    if {$dim > 1} { $con setDimension $dim }
    return $con
}

for {set i 0} {$i < 4} {incr i} {
    set f0 [lindex $fang $i]
    set f1 [lindex $fang [expr {($i+1) % 4}]]
    set a0 [lindex $f0 0]
    set a1 [lindex $f1 0]
    if {$a1 <= $a0} { set a1 [expr {$a1 + 2.0*$pi}] }
    set dim [segDim $foot [lindex $f0 1] [lindex $f1 1]]
    if {$dim <= 1} {
        puts "WARNING: no footprint segment joins corners [expr {$i+1}] and [expr {($i+1)%4+1}]"
    }
    set n [expr {$i + 1}]
    makeArc $rc $R $e1 $e2 $a0 $a1 $NSAMP "res-$n" $dim
    makeArc [vadd $rc $off] $R $e1 $e2 $a0 $a1 $NSAMP "jnc-$n" $dim
    puts [format "  res-%d / jnc-%d   %7.2f to %7.2f deg   dimension %d" \
        $n $n [expr {$a0*180.0/$pi}] [expr {$a1*180.0/$pi}] $dim]
}
puts "done - check res-* and jnc-*, then delete the old arcs"
