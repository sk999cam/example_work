package require PWI_Glyph 2

# Split connectors at their mutual intersections so the pieces can bound
# domains.
#
# Works by dense sampling to locate crossings, then bisecting in the
# connector's own parameter space to land on the intersection precisely.
# The parameterisation flag differs between builds, so it is probed
# first rather than assumed.
#
# Edit GROUPS below if the connector names differ.

set GROUPS {
    con-1 con-2 con-3 con-4
    cut-x1 cut-x2
    lat-1 lat-2 lat-3 lat-4
    ray-1 ray-2 ray-3 ray-4
}

set NSAMP 800        ;# samples per connector for the coarse crossing search
set NBISECT 45       ;# bisection steps to refine each crossing
set TOL 1.0e-7       ;# ignore crossings closer than this to an endpoint

# ----------------------------------------------------------------------
# Work out which flag this build uses for parametric evaluation
# ----------------------------------------------------------------------

set cons {}
foreach nm $GROUPS {
    set c [pw::GridEntity getByName $nm]
    if {$c == ""} {
        puts "note: '$nm' not found, skipping"
        continue
    }
    lappend cons [list $nm $c]
}
if {[llength $cons] < 2} {
    puts "ERROR: need at least two connectors"
    return
}

set probe [lindex [lindex $cons 0] 1]
set PFLAG ""
foreach f {-parameter -arc} {
    if {![catch {$probe getXYZ $f 0.5}]} { set PFLAG $f ; break }
}
if {$PFLAG eq ""} {
    puts "ERROR: neither getXYZ -parameter nor -arc works on this build"
    return
}
puts "using getXYZ $PFLAG"

proc clamp01 {t} {
    if {$t < 0.0} { return 0.0 }
    if {$t > 1.0} { return 1.0 }
    return $t
}

proc xyzAt {con t} {
    global PFLAG
    return [$con getXYZ $PFLAG [clamp01 $t]]
}

proc d2 {a b} {
    set s 0.0
    foreach x [lrange $a 0 1] y [lrange $b 0 1] {
        set s [expr {$s + ($x-$y)*($x-$y)}]
    }
    return $s
}

# 2D segment intersection in the plate plane; returns {u v} or {}
proc segInt {p1 p2 p3 p4} {
    set x1 [lindex $p1 0] ; set y1 [lindex $p1 1]
    set x2 [lindex $p2 0] ; set y2 [lindex $p2 1]
    set x3 [lindex $p3 0] ; set y3 [lindex $p3 1]
    set x4 [lindex $p4 0] ; set y4 [lindex $p4 1]
    set rx [expr {$x2-$x1}] ; set ry [expr {$y2-$y1}]
    set sx [expr {$x4-$x3}] ; set sy [expr {$y4-$y3}]
    set den [expr {$rx*$sy - $ry*$sx}]
    if {abs($den) < 1e-30} { return {} }
    set u [expr {(($x3-$x1)*$sy - ($y3-$y1)*$sx) / $den}]
    set v [expr {(($x3-$x1)*$ry - ($y3-$y1)*$rx) / $den}]
    if {$u < 0.0 || $u > 1.0 || $v < 0.0 || $v > 1.0} { return {} }
    return [list $u $v]
}

# ----------------------------------------------------------------------
# Sample every connector once
# ----------------------------------------------------------------------

set samples {}
foreach entry $cons {
    set c [lindex $entry 1]
    set pts {}
    for {set i 0} {$i <= $NSAMP} {incr i} {
        set t [expr {double($i)/$NSAMP}]
        lappend pts [list $t [xyzAt $c $t]]
    }
    lappend samples $pts
}

# ----------------------------------------------------------------------
# Find crossings, refine each by bisection on the two parameters
# ----------------------------------------------------------------------

array set cuts {}
set n [llength $cons]

for {set a 0} {$a < $n} {incr a} {
    for {set b [expr {$a+1}]} {$b < $n} {incr b} {
        set ca [lindex [lindex $cons $a] 1]
        set cb [lindex [lindex $cons $b] 1]
        set sa [lindex $samples $a]
        set sb [lindex $samples $b]

        for {set i 0} {$i < $NSAMP} {incr i} {
            set a0 [lindex $sa $i] ; set a1 [lindex $sa [expr {$i+1}]]
            for {set j 0} {$j < $NSAMP} {incr j} {
                set b0 [lindex $sb $j] ; set b1 [lindex $sb [expr {$j+1}]]
                set hit [segInt [lindex $a0 1] [lindex $a1 1] \
                                [lindex $b0 1] [lindex $b1 1]]
                if {$hit eq ""} { continue }

                # refine: shrink both parameter brackets around the crossing
                set ta0 [lindex $a0 0] ; set ta1 [lindex $a1 0]
                set tb0 [lindex $b0 0] ; set tb1 [lindex $b1 0]
                for {set k 0} {$k < $NBISECT} {incr k} {
                    set tam [expr {0.5*($ta0+$ta1)}]
                    set tbm [expr {0.5*($tb0+$tb1)}]
                    set pa0 [xyzAt $ca $ta0] ; set pa1 [xyzAt $ca $ta1]
                    set pb0 [xyzAt $cb $tb0] ; set pb1 [xyzAt $cb $tb1]
                    set h [segInt $pa0 $pa1 $pb0 $pb1]
                    if {$h eq ""} { break }
                    set u [lindex $h 0] ; set v [lindex $h 1]
                    set ta [expr {$ta0 + $u*($ta1-$ta0)}]
                    set tb [expr {$tb0 + $v*($tb1-$tb0)}]
                    set da [expr {0.25*($ta1-$ta0)}]
                    set db [expr {0.25*($tb1-$tb0)}]
                    # clamp: a crossing near an endpoint can otherwise push
                    # the bracket outside [0,1], which getXYZ rejects
                    set ta0 [clamp01 [expr {$ta-$da}]]
                    set ta1 [clamp01 [expr {$ta+$da}]]
                    set tb0 [clamp01 [expr {$tb-$db}]]
                    set tb1 [clamp01 [expr {$tb+$db}]]
                    if {$ta1 <= $ta0 || $tb1 <= $tb0} { break }
                }

                foreach {idx tt} [list $a $ta $b $tb] {
                    if {$tt > $TOL && $tt < [expr {1.0-$TOL}]} {
                        lappend cuts($idx) $tt
                    }
                }
            }
        }
    }
}

# ----------------------------------------------------------------------
# Split
# ----------------------------------------------------------------------

set total 0
for {set i 0} {$i < $n} {incr i} {
    set nm [lindex [lindex $cons $i] 0]
    set c  [lindex [lindex $cons $i] 1]
    if {![info exists cuts($i)]} {
        puts "  $nm : no intersections"
        continue
    }

    # merge near-duplicates
    set ts [lsort -real $cuts($i)]
    set keep {}
    foreach t $ts {
        set dup 0
        foreach u $keep { if {abs($t-$u) < 1e-5} { set dup 1 ; break } }
        if {!$dup} { lappend keep $t }
    }

    if {[catch {$c split $keep} res]} {
        puts "  $nm : split FAILED ($res)"
        puts "        parameters were: $keep"
        continue
    }
    puts "  $nm : split at [llength $keep] point(s) -> [llength $res] pieces"
    incr total [llength $res]
}

puts "done, [llength $cons] connectors -> $total pieces"
