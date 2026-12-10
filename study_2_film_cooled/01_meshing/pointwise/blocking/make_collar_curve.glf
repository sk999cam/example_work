package require PWI_Glyph 2

# Build the collar as a closed database curve directly from the XYZ file
# written by collar_gui.py.
#
# This bypasses the segment-file reader entirely - the points are fed to
# the Glyph API one at a time, so there is no file-format guessing.
#
# Expects collar.dat to contain either
#     x y z          (one triple per line)
# or  N              (a leading count, which is skipped)
#     x y z
# Blank lines and comment lines starting with # are ignored.

# All I/O sits in the meshing directory (the parent of pointwise/), found
# from this script's own path so it does not matter where Pointwise was
# started from. Pasting into the Glyph console instead falls back to pwd.
if {[info script] ne ""} {
    set baseDir [file dirname [file dirname [file normalize [info script]]]]
} else {
    set baseDir [pwd]
}

set inFile [file join $baseDir artifacts collar.dat]

# ----------------------------------------------------------------------
# Read the points
# ----------------------------------------------------------------------

set pts {}
set fp [open $inFile r]
while {[gets $fp line] >= 0} {
    set line [string trim $line]
    if {$line eq "" || [string index $line 0] eq "#"} { continue }
    set vals [regexp -all -inline {[-+0-9.eEdD]+} $line]
    if {[llength $vals] == 3} {
        lappend pts [list [lindex $vals 0] [lindex $vals 1] [lindex $vals 2]]
    } elseif {[llength $vals] == 1} {
        # leading point count - ignore
        continue
    }
}
close $fp

puts "read [llength $pts] points from $inFile"
if {[llength $pts] < 4} {
    puts "ERROR: not enough points"
    return
}

# A spline segment has no close method - a closed curve is made by
# repeating the first point as the last. Ensure that is the case.
set first [lindex $pts 0]
set last  [lindex $pts end]
set d 0.0
foreach a $first b $last { set d [expr {$d + ($a-$b)*($a-$b)}] }
if {$d > 1e-20} {
    lappend pts $first
    puts "appended closing point -> [llength $pts] points"
} else {
    puts "already closed ([llength $pts] points)"
}

# ----------------------------------------------------------------------
# Build the curve
# ----------------------------------------------------------------------

set mode [pw::Application begin Create]

set seg [pw::SegmentSpline create]
foreach p $pts {
    $seg addPoint $p
}
$seg setSlope Free

set curve [pw::Curve create]
$curve addSegment $seg
$curve setName "collar_db"

$mode end

puts "created database curve 'collar_db'"
puts "length = [$curve getLength -arc 1.0]"
