package require PWI_Glyph 2

# Dump the footprint loop and the domain rectangle to text files
# for the Python collar generator.
#
# Uses getXYZ -arc, which returns real coordinates. (getPosition -arc
# returns a parametric descriptor, not XYZ - that is what produced the
# empty file previously.)
#
# Sampling by arc length rather than by grid point means this also works
# on connectors that have not been dimensioned yet.

# All I/O sits in the meshing directory (the parent of pointwise/), found
# from this script's own path so it does not matter where Pointwise was
# started from. Pasting into the Glyph console instead falls back to pwd.
if {[info script] ne ""} {
    set outDir [file dirname [file dirname [file normalize [info script]]]]
} else {
    set outDir [pwd]
}

set footprintCons {con-5-split-1 con-5-split-2 con-5-split-3 con-5-split-4}
set domainCons    {con-1 con-2 con-3 con-4}

set nFoot 400   ;# samples per footprint segment
set nDom    2   ;# samples per domain edge (straight lines)


proc dumpCons {conNames nSamp path} {
    set fp [open $path w]
    set total 0
    foreach nm $conNames {
        set con [pw::GridEntity getByName $nm]
        if {$con == ""} {
            puts "  WARNING: connector $nm not found"
            continue
        }
        for {set i 0} {$i < $nSamp} {incr i} {
            set s [expr {double($i) / double($nSamp - 1)}]
            set xyz [$con getXYZ -arc $s]
            puts $fp [format "%.12e %.12e %.12e" \
                [lindex $xyz 0] [lindex $xyz 1] [lindex $xyz 2]]
            incr total
        }
        puts $fp ""
        puts "  $nm  ($nSamp pts)"
    }
    close $fp
    puts "  wrote $path  ($total points)"
}

puts "footprint:"
dumpCons $footprintCons $nFoot [file join $outDir artifacts footprint_pts.txt]

puts "domain:"
dumpCons $domainCons $nDom [file join $outDir artifacts domain_pts.txt]
