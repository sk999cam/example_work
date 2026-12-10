package require PWI_Glyph 2

# Build the metering/diffuser junction circle as four connectors, by
# translating the four reservoir arcs along the hole axis.
#
# The metering section is a straight cylinder, so the junction circle is
# the reservoir circle moved up the axis by the metering length. Copying
# the arcs (rather than splitting a new circle) keeps the four junction
# corners exactly in line with the reservoir corners, so the metering
# wall lines come out parallel to the axis.
#
# Each new arc gets the same dimension as the reservoir arc it came from.

# names of the four reservoir arcs
set RES_ARCS {con-9-split-1 con-9-split-2 con-9-split-3 con-9-split-4}

# distance along the hole axis from the reservoir face to the start of
# the diffuser, in metres. Leave at 0 to detect it from the CAD.
set METER_LEN 0.0

# the hole plug model, used for detection
set PLUG_NAME "hole_plug"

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


# ----------------------------------------------------------------------
# reservoir circle: centre, radius, axis
# ----------------------------------------------------------------------

set arcs {}
foreach nm $RES_ARCS {
    set c [pw::GridEntity getByName $nm]
    if {$c == ""} {
        puts "ERROR: '$nm' not found - edit RES_ARCS"
        return
    }
    lappend arcs $c
}

set cen {0.0 0.0 0.0}
set npt 0
foreach c $arcs {
    for {set i 0} {$i < 50} {incr i} {
        set cen [vadd $cen [$c getXYZ -arc [expr {double($i)/50.0}]]]
        incr npt
    }
}
set cen [vscale $cen [expr {1.0/$npt}]]

set pa [[lindex $arcs 0] getXYZ -arc 0.0]
set pb [[lindex $arcs 1] getXYZ -arc 0.5]
set axis [vunit [vcross [vsub $pa $cen] [vsub $pb $cen]]]

# point the axis toward the plate (increasing z)
if {[lindex $axis 2] < 0.0} { set axis [vscale $axis -1.0] }

set R [vnorm [vsub $pa $cen]]
puts "reservoir centre $cen"
puts "radius [format %.6f $R]   (D/2 = 0.003875)"
puts "axis toward plate $axis"

# ----------------------------------------------------------------------
# detect the metering length
#
# Put temporary connectors on every edge of the plug, then look for edges
# lying on the metering cylinder (radius R) at a single constant axial
# station above the reservoir. On the lateral and forward walls the
# diffuser starts exactly there, so those edges mark the junction.
# The temporary connectors are deleted afterwards.
# ----------------------------------------------------------------------

if {$METER_LEN <= 0.0} {
    set plug ""
    foreach cmd [list "pw::DatabaseEntity getByName $PLUG_NAME" \
                      "pw::Model getByName $PLUG_NAME"] {
        if {![catch {eval $cmd} res] && $res ne ""} { set plug $res ; break }
    }
    if {$plug eq ""} {
        puts "ERROR: could not find database entity '$PLUG_NAME' - set PLUG_NAME"
        puts "       or set METER_LEN by hand"
        return
    }

    if {[catch {pw::Connector createOnDatabase [list $plug]} tmp]} {
        puts "ERROR: createOnDatabase failed: $tmp"
        puts "       set METER_LEN by hand instead"
        return
    }
    puts "scanning [llength $tmp] plug edges"

    set found {}
    foreach c $tmp {
        set ok 1 ; set smin 1e30 ; set smax -1e30
        for {set k 0} {$k <= 20} {incr k} {
            set q [vsub [$c getXYZ -arc [expr {double($k)/20.0}]] $cen]
            set sa [vdot $q $axis]
            set r  [vnorm [vsub $q [vscale $axis $sa]]]
            if {abs($r - $R) > 0.02*$R} { set ok 0 ; break }
            if {$sa < $smin} { set smin $sa }
            if {$sa > $smax} { set smax $sa }
        }
        # on the cylinder, at one station, and clear of the reservoir
        if {$ok && ($smax - $smin) < 1e-3*$R && $smin > 0.1*$R} {
            lappend found [expr {0.5*($smin + $smax)}]
        }
    }

    foreach c $tmp { catch {$c delete} }

    if {[llength $found] == 0} {
        puts "ERROR: no junction edge found on the plug - set METER_LEN by hand"
        return
    }
    set found [lsort -real $found]
    set METER_LEN [lindex $found [expr {[llength $found]/2}]]
    puts [format "junction edges found: %d   stations %s" \
        [llength $found] $found]
    puts [format "metering length detected: %.6f m  (%.3f D)" \
        $METER_LEN [expr {$METER_LEN/0.00775}]]
    if {[lindex $found end] - [lindex $found 0] > 1e-3*$R} {
        puts "WARNING: junction edges disagree - check before building on this"
    }
}

set off [vscale $axis $METER_LEN]
puts "junction centre [vadd $cen $off]"

# ----------------------------------------------------------------------
# translated copies
# ----------------------------------------------------------------------

set made {}
set i 1
foreach c $arcs {
    set seg [pw::SegmentSpline create]
    for {set k 0} {$k <= $NSAMP} {incr k} {
        $seg addPoint [vadd [$c getXYZ -arc [expr {double($k)/$NSAMP}]] $off]
    }
    $seg setSlope Free
    set con [pw::Connector create]
    $con addSegment $seg
    $con setName "junc-$i"
    set dim [$c getDimension]
    if {$dim > 1} { $con setDimension $dim }
    puts [format "  junc-%d  from %-16s dimension %d" $i [$c getName] $dim]
    lappend made $con
    incr i
}

puts "created [llength $made] junction arcs"
