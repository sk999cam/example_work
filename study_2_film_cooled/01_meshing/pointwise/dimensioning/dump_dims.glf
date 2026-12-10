package require PWI_Glyph 2

# Export the current dimensioning state for analyse_dims.py (plan step 1).
# Read-only. Writes meshing/dims.json.
#
# API verified by probe_dims.glf on 2024.1:
#   $dom getDimensions              -> {ni nj}    (NOT getDimension)
#   $dom getEdgeCount / getEdge n   -> pw::Edge   (edges 1&3, 2&4 opposite)
#   $edge getConnectorCount / getConnector i / getConnectorOrientation i
#   $con getDimension               -> int        (NOT getDimensions)
#   $con getXYZ -grid i             -> {x y z}    1-BASED, 0 errors
#   $con getSubConnectorCount       -> >1 means break points present
#   $con getDistribution s          -> handle string names the class
#   $dist getBeginSpacing           -> pw::Spacing, getValue 0.0 = automatic
#
# Because getValue is 0.0 (automatic) on every connector here, the real
# end spacings are computed from the grid points instead.

if {[info script] ne ""} {
    set baseDir [file dirname [file dirname [file normalize [info script]]]]
} else {
    set baseDir [pwd]
}
set outFile [file join $baseDir artifacts dims.json]

proc jstr {s} { return "\"[string map {\\ \\\\ \" \\\"} $s]\"" }

set doms [pw::Grid getAll -type pw::Domain]
set cons [pw::Grid getAll -type pw::Connector]

if {[llength $doms] == 0} {
    puts "no domains - assemble them first"
    return
}

set fp [open $outFile w]
puts $fp "{"
puts $fp "  \"n_domains\": [llength $doms],"
puts $fp "  \"n_connectors\": [llength $cons],"

# ---------------------------------------------------------------- connectors
puts $fp "  \"connectors\": \{"
set firstC 1
foreach c $cons {
    if {!$firstC} { puts $fp "    ," }
    set firstC 0
    set n [$c getDimension]
    set nm [$c getName]

    set len 0.0
    catch {set len [$c getLength -arc 1.0]}
    set nsub 1
    catch {set nsub [$c getSubConnectorCount]}

    set dcls "unknown"
    set sb 0.0
    set se 0.0
    if {![catch {$c getDistribution 1} dist]} {
        # The handle string is e.g. ::pw::DistributionTanh_7
        set dcls $dist
        regexp {::pw::(\w+?)_\d+$} $dist -> dcls
        catch {set sb [[$dist getBeginSpacing] getValue]}
        catch {set se [[$dist getEndSpacing]   getValue]}
    }

    puts $fp "    [jstr $nm]: \{"
    puts $fp "      \"dim\": $n,"
    puts $fp [format "      \"length\": %.12e," $len]
    puts $fp "      \"subcons\": $nsub,"
    puts $fp "      \"dist\": [jstr $dcls],"
    puts $fp [format "      \"nominal_begin_spacing\": %.12e," $sb]
    puts $fp [format "      \"nominal_end_spacing\": %.12e," $se]

    # Grid points, the authoritative record of the actual distribution.
    puts $fp "      \"xyz\": \["
    for {set i 1} {$i <= $n} {incr i} {
        set p [$c getXYZ -grid $i]
        set sep ","
        if {$i == $n} { set sep "" }
        puts $fp [format "        \[%.12e, %.12e, %.12e\]%s" \
            [lindex $p 0] [lindex $p 1] [lindex $p 2] $sep]
    }
    puts $fp "      \]"
    puts $fp "    \}"
}
puts $fp "  \},"

# ------------------------------------------------------------------ domains
puts $fp "  \"domains\": \{"
set firstD 1
foreach d $doms {
    if {!$firstD} { puts $fp "    ," }
    set firstD 0
    set dims [$d getDimensions]
    puts $fp "    [jstr [$d getName]]: \{"
    puts $fp "      \"dims\": \[[join $dims {, }]\],"
    puts $fp "      \"cells\": [$d getCellCount],"
    puts $fp "      \"edges\": \["
    set ne [$d getEdgeCount]
    for {set e 1} {$e <= $ne} {incr e} {
        set edge [$d getEdge $e]
        set nc [$edge getConnectorCount]
        set items {}
        for {set k 1} {$k <= $nc} {incr k} {
            set con [$edge getConnector $k]
            set orient "Same"
            catch {set orient [$edge getConnectorOrientation $k]}
            lappend items "\{\"con\": [jstr [$con getName]], \"orient\": [jstr $orient]\}"
        }
        set sep ","
        if {$e == $ne} { set sep "" }
        puts $fp "        \{\"index\": $e, \"dim\": [$edge getDimension],\
 \"cons\": \[[join $items {, }]\]\}$sep"
    }
    puts $fp "      \]"
    puts $fp "    \}"
}
puts $fp "  \}"
puts $fp "}"
close $fp

puts "domains [llength $doms]  connectors [llength $cons]"
puts "wrote $outFile"
