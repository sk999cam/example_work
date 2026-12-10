package require PWI_Glyph 2

# Build the blocking connectors from blocks.txt (written by
# optimise_blocks.py -- NOT blocks_gui.py, which is superseded).
#
# Creates:
#   2 outer vertical cuts   (straight, full span)
#   4 lateral curves        (collar corner -> outer cut -> domain boundary)
#   4 corner rays           (collar corner -> spanwise boundary)
#
# Connectors are created undimensioned. Dimensioning, domain assembly and
# elliptic smoothing are all done in Pointwise afterwards.

# All I/O sits in the meshing directory (the parent of pointwise/), found
# from this script's own path so it does not matter where Pointwise was
# started from. Pasting into the Glyph console instead falls back to pwd.
if {[info script] ne ""} {
    set baseDir [file dirname [file dirname [file normalize [info script]]]]
} else {
    set baseDir [pwd]
}

set inFile [file join $baseDir artifacts blocks.txt]

# ----------------------------------------------------------------------
# Read the file: a header line of six numbers, a z value, then two
# sections of blank-line-separated polylines.
# ----------------------------------------------------------------------

set section ""
set hdr {}
set z 0.0
set laterals {}
set rays {}
set cur {}

set fp [open $inFile r]
while {[gets $fp line] >= 0} {
    set line [string trim $line]
    if {[string index $line 0] eq "#"} {
        if {[llength $cur] > 1} {
            if {$section eq "lat"} { lappend laterals $cur } \
            elseif {$section eq "ray"} { lappend rays $cur }
        }
        set cur {}
        if {[string match "*x1 x2*" $line]}    { set section "hdr" } \
        elseif {[string match "*plane z*" $line]} { set section "z" } \
        elseif {[string match "*laterals*" $line]} { set section "lat" } \
        elseif {[string match "*rays*" $line]}     { set section "ray" }
        continue
    }
    if {$line eq ""} {
        if {[llength $cur] > 1} {
            if {$section eq "lat"} { lappend laterals $cur } \
            elseif {$section eq "ray"} { lappend rays $cur }
        }
        set cur {}
        continue
    }
    set v [regexp -all -inline {[-+0-9.eEdD]+} $line]
    switch $section {
        hdr { set hdr $v }
        z   { set z [lindex $v 0] }
        default {
            if {[llength $v] >= 3} {
                lappend cur [list [lindex $v 0] [lindex $v 1] [lindex $v 2]]
            }
        }
    }
}
if {[llength $cur] > 1} {
    if {$section eq "lat"} { lappend laterals $cur } \
    elseif {$section eq "ray"} { lappend rays $cur }
}
close $fp

if {[llength $hdr] < 6} {
    puts "ERROR: could not read the header from $inFile"
    return
}
foreach {X1 X2 XIN_UP XIN_DN YIN_UP YIN_DN} $hdr break

puts "x1 = $X1   x2 = $X2"
puts "laterals: [llength $laterals]   rays: [llength $rays]"

# ----------------------------------------------------------------------
# Spanwise extent, taken from the existing domain connectors
# ----------------------------------------------------------------------

set ymin 1e30
set ymax -1e30
foreach nm {con-1 con-2 con-3 con-4} {
    set c [pw::GridEntity getByName $nm]
    if {$c == ""} { continue }
    foreach s {0.0 1.0} {
        set p [$c getXYZ -arc $s]
        set y [lindex $p 1]
        if {$y < $ymin} { set ymin $y }
        if {$y > $ymax} { set ymax $y }
    }
}
puts "span: $ymin to $ymax"

# ----------------------------------------------------------------------
# Create the connectors
# ----------------------------------------------------------------------

proc makePolyline {pts name} {
    set seg [pw::SegmentSpline create]
    foreach p $pts { $seg addPoint $p }
    $seg setSlope Free
    set con [pw::Connector create]
    $con addSegment $seg
    $con setName $name
    return $con
}

proc makeLine {p0 p1 name} {
    set seg [pw::SegmentSpline create]
    $seg addPoint $p0
    $seg addPoint $p1
    set con [pw::Connector create]
    $con addSegment $seg
    $con setName $name
    return $con
}

set made {}

# outer vertical cuts
set i 1
foreach xc [list $X1 $X2] {
    set nm "cut-x$i"
    lappend made [makeLine [list $xc $ymin $z] [list $xc $ymax $z] $nm]
    puts "  $nm  at x = $xc"
    incr i
}

# laterals and rays
set i 1
foreach pl $laterals {
    lappend made [makePolyline $pl "lat-$i"]
    puts "  lat-$i  ([llength $pl] pts)"
    incr i
}
set i 1
foreach pl $rays {
    lappend made [makePolyline $pl "ray-$i"]
    puts "  ray-$i  ([llength $pl] pts)"
    incr i
}

puts "created [llength $made] connectors, all undimensioned"
