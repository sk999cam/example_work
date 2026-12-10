package require PWI_Glyph 2

# Dump the dimensions and spacings of a reference grid (Bin & Yang 7-7-7).
#
# Read-only with respect to the project: it RESETS the application and
# loads the named file, so DO NOT run this in a session holding unsaved
# work. Intended for batch:
#
#   /opt/Pointwise/2024.1/pointwise -b dump_reference_grid.glf <file.pw> <out.json>
#
# Falls back to the scratchpad copy of the Bin & Yang 0D case.

set inFile  [lindex $argv 0]
set outFile [lindex $argv 1]

if {$inFile eq ""} {
    set inFile "/path/to/reference/0D.pw"
}
if {$outFile eq ""} {
    if {[info script] ne ""} {
        set baseDir [file dirname [file dirname [file normalize [info script]]]]
    } else {
        set baseDir [pwd]
    }
    set outFile [file join $baseDir artifacts reference_grid.json]
}

puts "loading $inFile ..."
puts "  (1.8 GB - this will take a while)"
pw::Application reset
if {[catch {pw::Application load $inFile} err]} {
    puts "LOAD FAILED: $err"
    exit 1
}
puts "loaded."

proc jstr {s} { return "\"[string map {\\ \\\\ \" \\\"} $s]\"" }

set blks [pw::Grid getAll -type pw::Block]
set doms [pw::Grid getAll -type pw::Domain]
set cons [pw::Grid getAll -type pw::Connector]

puts "blocks [llength $blks]  domains [llength $doms]  connectors [llength $cons]"

set fp [open $outFile w]
puts $fp "{"
puts $fp "  \"source\": [jstr $inFile],"
puts $fp "  \"n_blocks\": [llength $blks],"
puts $fp "  \"n_domains\": [llength $doms],"
puts $fp "  \"n_connectors\": [llength $cons],"

# ------------------------------------------------------------------ blocks
set totalPts 0
set totalCells 0
puts $fp "  \"blocks\": \["
set first 1
foreach b $blks {
    set dims "null"
    catch {set dims "\[[join [$b getDimensions] {, }]\]"}
    set np 0
    set nc 0
    catch {set np [$b getPointCount]}
    catch {set nc [$b getCellCount]}
    incr totalPts $np
    incr totalCells $nc
    if {!$first} { puts $fp "    ," }
    set first 0
    puts $fp "    {\"name\": [jstr [$b getName]], \"dims\": $dims, \"points\": $np, \"cells\": $nc}"
}
puts $fp "  \],"
puts $fp "  \"total_points\": $totalPts,"
puts $fp "  \"total_cells\": $totalCells,"

# -------------------------------------------------------------- connectors
# Per connector: dimension, length, and min/max grid spacing. The global
# minimum spacing is the near-wall spacing we are after.
set gmin 1e30
set gminCon ""
puts $fp "  \"connectors\": \["
set first 1
foreach c $cons {
    set n [$c getDimension]
    set len 0.0
    catch {set len [$c getLength -arc 1.0]}
    set smin 1e30
    set smax 0.0
    if {$n > 1} {
        set prev [$c getXYZ -grid 1]
        for {set i 2} {$i <= $n} {incr i} {
            set cur [$c getXYZ -grid $i]
            set dx [expr {[lindex $cur 0] - [lindex $prev 0]}]
            set dy [expr {[lindex $cur 1] - [lindex $prev 1]}]
            set dz [expr {[lindex $cur 2] - [lindex $prev 2]}]
            set d [expr {sqrt($dx*$dx + $dy*$dy + $dz*$dz)}]
            if {$d < $smin} { set smin $d }
            if {$d > $smax} { set smax $d }
            set prev $cur
        }
    }
    if {$smin < $gmin} { set gmin $smin ; set gminCon [$c getName] }
    if {!$first} { puts $fp "    ," }
    set first 0
    puts $fp [format "    {\"name\": %s, \"dim\": %d, \"length\": %.9e, \"smin\": %.9e, \"smax\": %.9e}" \
        [jstr [$c getName]] $n $len $smin $smax]
}
puts $fp "  \],"
puts $fp [format "  \"min_spacing\": %.9e," $gmin]
puts $fp "  \"min_spacing_connector\": [jstr $gminCon]"
puts $fp "}"
close $fp

puts ""
puts "total points: $totalPts   total cells: $totalCells"
puts [format "min spacing:  %.6e   on %s" $gmin $gminCon]
puts "wrote $outFile"
