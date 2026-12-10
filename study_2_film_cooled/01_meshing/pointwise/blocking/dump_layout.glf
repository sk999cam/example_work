package require PWI_Glyph 2

# Export the current plate-plane layout for the Python block designer.
#
# Writes one file with named sections:
#   # domain      the four rectangle edges
#   # footprint   the four breakout segments
#   # collar      the four collar segments
#   # radials     the four footprint-to-collar connectors
#
# Each section is a set of blank-line-separated polylines.

# All I/O sits in the meshing directory (the parent of pointwise/), found
# from this script's own path so it does not matter where Pointwise was
# started from. Pasting into the Glyph console instead falls back to pwd.
if {[info script] ne ""} {
    set baseDir [file dirname [file dirname [file normalize [info script]]]]
} else {
    set baseDir [pwd]
}

set outFile [file join $baseDir artifacts layout.txt]

set groups {
    domain    {con-1 con-2 con-3 con-4}
    footprint {con-5-split-1 con-5-split-2 con-5-split-3 con-5-split-4}
    collar    {con-5-split-6 con-5-split-7 con-5-split-8 con-5-split-5}
    radials   {con-5 con-6 con-7 con-8}
}

set nSamp 200

set fp [open $outFile w]
foreach {label names} $groups {
    puts $fp "# $label"
    puts "  $label:"
    foreach nm $names {
        set con [pw::GridEntity getByName $nm]
        if {$con == ""} {
            puts "    WARNING: '$nm' not found - skipped"
            continue
        }
        for {set i 0} {$i < $nSamp} {incr i} {
            set s [expr {double($i) / double($nSamp - 1)}]
            set xyz [$con getXYZ -arc $s]
            puts $fp [format "%.12e %.12e %.12e" \
                [lindex $xyz 0] [lindex $xyz 1] [lindex $xyz 2]]
        }
        puts $fp ""
        puts "    $nm"
    }
}
close $fp
puts "wrote $outFile"
