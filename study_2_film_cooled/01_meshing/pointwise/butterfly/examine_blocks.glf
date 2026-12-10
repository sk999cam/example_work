package require PWI_Glyph 2

# Volume-cell quality for every block. The domain script only checks
# faces; this is what catches cells folded through each other inside a
# block (negative Jacobian / volume).

set blks [pw::Grid getAll -type pw::Block]
if {[llength $blks] == 0} {
    puts "no blocks"
    return
}

foreach fn {BlockJacobian BlockVolume BlockSkewEquiangle \
            BlockMinimumAngle BlockMaximumAngle BlockAspectRatio} {
    puts ""
    puts "=== $fn ==="
    if {[catch {pw::Examine create $fn} exam]} {
        puts "  unavailable: $exam"
        continue
    }
    foreach b $blks {
        $exam removeAll
        $exam addEntity $b
        $exam examine
        puts [format "  %-18s min %12.5g   max %12.5g   avg %12.5g" \
            [$b getName] [$exam getMinimum] [$exam getMaximum] [$exam getAverage]]
    }
    $exam delete
}

puts ""
puts "=== size ==="
foreach b $blks {
    puts [format "  %-18s %s   %d cells" \
        [$b getName] [$b getDimensions] [$b getCellCount]]
}
