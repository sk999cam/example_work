package require PWI_Glyph 2

# Probe the Glyph API needed by dump_dims.glf (plan step 1).
#
# Read-only. Changes nothing. Run it, then send back probe_dims.txt.
#
# What it needs to establish:
#   1. domain -> IJ dimensions
#   2. domain -> its four edges, each edge -> its connectors, in order,
#      with orientation  (the unverified part of the plan)
#   3. connector -> grid-point XYZ via  getXYZ -grid  (1-based?)
#   4. connector -> subconnector count  (break points: the fan-shaped
#      distribution bug came from points split across hidden subcons)
#   5. connector -> current distribution, and its begin/end spacing

if {[info script] ne ""} {
    set baseDir [file dirname [file dirname [file normalize [info script]]]]
} else {
    set baseDir [pwd]
}
set outFile [file join $baseDir artifacts probe_dims.txt]
set fp [open $outFile w]

proc emit {msg} {
    global fp
    puts $fp $msg
    puts $msg
}

# try NAME SCRIPT -- run SCRIPT, report OK + result or FAILED + error.
# Returns the result, or the empty string on failure.
proc try {name script} {
    if {[catch {uplevel 1 $script} res]} {
        emit [format "    %-42s FAILED: %s" $name $res]
        return ""
    }
    set show $res
    if {[string length $show] > 120} {
        set show "[string range $show 0 117]..."
    }
    emit [format "    %-42s OK: %s" $name $show]
    return $res
}

emit "=== inventory ==="
set doms [pw::Grid getAll -type pw::Domain]
set cons [pw::Grid getAll -type pw::Connector]
set blks [pw::Grid getAll -type pw::Block]
emit "  domains:    [llength $doms]"
emit "  connectors: [llength $cons]"
emit "  blocks:     [llength $blks]"

if {[llength $doms] == 0} {
    emit "no domains - assemble them first"
    close $fp
    return
}

# ---------------------------------------------------------------- domains
# Probe the edge API in detail on the first domain only, then, if it
# works, summarise across all of them.

set d [lindex $doms 0]
emit ""
emit "=== domain API, probed on [$d getName] ==="
emit "  handle: $d"
try "getName"              {$d getName}
try "getType"              {$d getType}
try "getDimensions"        {$d getDimensions}
try "getDimension"         {$d getDimension}
try "getCellCount"         {$d getCellCount}
try "getPoint {1 1}"       {$d getPoint [list 1 1]}
try "getEdgeCount"         {$d getEdgeCount}


emit ""
emit "=== edge API, probed on [$d getName] ==="
if {[catch {$d getEdgeCount} nEdge]} {
    emit "  getEdgeCount FAILED - edge walk not available, trying alternatives"
    try "getEdges"          {$d getEdges}
    try "getBoundaries"     {$d getBoundaries}
} else {
    emit "  getEdgeCount = $nEdge"
    for {set e 1} {$e <= $nEdge} {incr e} {
        emit "  -- edge $e --"
        if {[catch {$d getEdge $e} edge]} {
            emit "    getEdge $e  FAILED: $edge"
            continue
        }
        emit "    handle: $edge"
        try "  \$edge getConnectorCount"  {$edge getConnectorCount}
        try "  \$edge getDimension"       {$edge getDimension}
        if {![catch {$edge getConnectorCount} nc]} {
            for {set c 1} {$c <= $nc} {incr c} {
                if {[catch {$edge getConnector $c} con]} {
                    emit "    getConnector $c  FAILED: $con"
                    continue
                }
                set orient "?"
                catch {set orient [$edge getConnectorOrientation $c]} orient
                emit [format "      con %d: %-16s dim %-5s orient %s" \
                    $c [$con getName] [$con getDimension] $orient]
            }
        }
    }
}

# ---------------------------------------------------------------- connectors
set c [lindex $cons 0]
emit ""
emit "=== connector API, probed on [$c getName] ==="
emit "  handle: $c"
try "getName"                 {$c getName}
try "getDimension"            {$c getDimension}
try "getLength -arc 1.0"      {$c getLength -arc 1.0}
try "getSubConnectorCount"    {$c getSubConnectorCount}
try "getXYZ -grid 1"          {$c getXYZ -grid 1}
try "getXYZ -grid 2"          {$c getXYZ -grid 2}
try "getXYZ -grid \[dim\]"    {$c getXYZ -grid [$c getDimension]}
try "getXYZ -grid 0 (expect fail)" {$c getXYZ -grid 0}
try "getAverageSpacing"       {$c getAverageSpacing}

emit ""
emit "=== distribution API, probed on [$c getName] ==="
if {![catch {$c getSubConnectorCount} nsub]} {
    emit "  subconnector count = $nsub   (>1 means break points present)"
    for {set s 1} {$s <= $nsub} {incr s} {
        emit "  -- subconnector $s --"
        if {[catch {$c getDistribution $s} dist]} {
            emit "    getDistribution $s  FAILED: $dist"
            continue
        }
        # The handle itself names the class, e.g. ::pw::DistributionTanh_1
        emit "    handle: $dist   <- class is in the handle name"
        set b [try "  \$dist getBeginSpacing" {$dist getBeginSpacing}]
        set e [try "  \$dist getEndSpacing"   {$dist getEndSpacing}]
        if {$b ne ""} { try "  \$beginSpacing getValue" {$b getValue} }
        if {$e ne ""} { try "  \$endSpacing   getValue" {$e getValue} }
        try "  \$dist getVariable"    {$dist getVariable}
    }
}

# ---------------------------------------------------------------- summary
emit ""
emit "=== all domains: name, dims, edge/connector counts ==="
foreach d $doms {
    set dims "?"
    catch {set dims [$d getDimensions]}
    set ne "?"
    catch {set ne [$d getEdgeCount]}
    set parts {}
    if {$ne ne "?"} {
        for {set e 1} {$e <= $ne} {incr e} {
            if {[catch {$d getEdge $e} edge]} { lappend parts "?" ; continue }
            if {[catch {$edge getConnectorCount} nc]} { lappend parts "?" ; continue }
            lappend parts $nc
        }
    }
    emit [format "  %-10s dims %-12s edges %-3s cons/edge {%s}" \
        [$d getName] $dims $ne [join $parts " "]]
}

emit ""
emit "=== all connectors: name, dim, subcons, distribution class ==="
foreach c $cons {
    set nsub "?"
    catch {set nsub [$c getSubConnectorCount]}
    set dcls "?"
    catch {set dcls [$c getDistribution 1]}
    emit [format "  %-18s dim %-6s subcons %-4s dist %s" \
        [$c getName] [$c getDimension] $nsub $dcls]
}

close $fp
puts ""
puts "wrote $outFile"
