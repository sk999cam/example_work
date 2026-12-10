package require PWI_Glyph 2

# Quality report for every domain in the project.

set doms [pw::Grid getAll -type pw::Domain]
if {[llength $doms] == 0} {
    puts "no domains - assemble them first"
    return
}

# Print every domain metric this build offers, for reference.
puts "=== available domain metrics ==="
foreach n [pw::Examine getFunctionNames] {
    if {[string match "Domain*" $n]} { puts "  $n" }
}

foreach fn {DomainSkewEquiangle DomainMinimumAngle DomainMaximumAngle DomainAspectRatio DomainJacobian DomainArea} {
    puts ""
    puts "=== $fn ==="
    set exam [pw::Examine create $fn]
    foreach d $doms {
        $exam removeAll
        $exam addEntity $d
        $exam examine
        puts [format "  %-8s min %12.5g   max %12.5g   avg %12.5g" \
            [$d getName] [$exam getMinimum] [$exam getMaximum] [$exam getAverage]]
    }
    $exam delete
}

puts ""
puts "=== size ==="
foreach d $doms {
    puts [format "  %-8s %8d cells" [$d getName] [$d getCellCount]]
}
