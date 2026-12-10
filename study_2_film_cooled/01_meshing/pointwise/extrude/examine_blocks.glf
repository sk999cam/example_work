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
set totPts   0
set totCells 0
foreach b $blks {
    lassign [$b getDimensions] ni nj nk
    set np [expr {wide($ni) * $nj * $nk}]
    set nc [expr {wide($ni-1) * ($nj-1) * ($nk-1)}]
    incr totPts   $np
    incr totCells $nc
    puts [format "  %-22s %4d %4d %4d   %12d points   %12d cells" \
        [$b getName] $ni $nj $nk $np $nc]
}

# Per-block sum, so points on a shared block interface are counted once per
# block that owns them. That is what the solver stores and computes on
# (each block carries its own copy of its faces), so it is the number that
# matters for memory, cost and load balance. It is slightly more than the
# number of geometrically distinct points.
puts ""
puts "=== whole mesh ==="
puts [format "  blocks  %d" [llength $blks]]
puts [format "  points  %d   (%.3f million, per-block sum)" $totPts [expr {$totPts/1.0e6}]]
puts [format "  cells   %d   (%.3f million)" $totCells [expr {$totCells/1.0e6}]]
