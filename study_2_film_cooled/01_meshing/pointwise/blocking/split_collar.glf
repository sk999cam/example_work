package require PWI_Glyph 2

# Split the collar connector so its four corners are the nearest points
# to the four footprint corners, then give each collar segment the same
# dimension as the footprint segment it faces.
#
# Nearest-point (rather than equal-angle) keeps the radial connectors
# closer to perpendicular to both curves, which is better for cell
# quality in the collar blocks.
#
# Distances are computed by dense sampling with getXYZ -arc, which is a
# call we know works, rather than by a closest-point API.

set collarName "con-5"
set footNames  {con-5-split-1 con-5-split-2 con-5-split-3 con-5-split-4}

set nSample 4000     ;# collar samples used for the nearest-point search

# ----------------------------------------------------------------------

proc dist2 {a b} {
    set d 0.0
    foreach x $a y $b { set d [expr {$d + ($x-$y)*($x-$y)}] }
    return $d
}

set collar [pw::GridEntity getByName $collarName]
if {$collar == ""} {
    puts "ERROR: collar connector '$collarName' not found"
    return
}

# ----------------------------------------------------------------------
# 1. Gather the footprint corners (the shared endpoints of the segments)
# ----------------------------------------------------------------------

set footCons {}
set rawEnds {}
foreach nm $footNames {
    set c [pw::GridEntity getByName $nm]
    if {$c == ""} {
        puts "ERROR: footprint connector '$nm' not found"
        return
    }
    lappend footCons $c
    # Both endpoints - adjacent segments share corners, so taking only
    # arc 0.0 collects some corners twice and misses others entirely.
    lappend rawEnds [$c getXYZ -arc 0.0]
    lappend rawEnds [$c getXYZ -arc 1.0]
}

# Dedupe to the unique corners
set corners {}
foreach p $rawEnds {
    set dup 0
    foreach q $corners {
        if {[dist2 $p $q] < 1e-14} { set dup 1 ; break }
    }
    if {!$dup} { lappend corners $p }
}

puts "footprint corners ([llength $corners] unique from [llength $rawEnds] endpoints):"
foreach p $corners { puts "  $p" }

if {[llength $corners] != 4} {
    puts "ERROR: expected 4 unique corners, got [llength $corners]"
    return
}

# ----------------------------------------------------------------------
# 2. Sample the collar and find the nearest arc value to each corner
# ----------------------------------------------------------------------

set sampleXYZ {}
set sampleArc {}
for {set i 0} {$i < $nSample} {incr i} {
    set s [expr {double($i) / double($nSample)}]
    lappend sampleArc $s
    lappend sampleXYZ [$collar getXYZ -arc $s]
}

set splitArcs {}
foreach corner $corners {
    set best 1e30
    set bestArc 0.0
    for {set i 0} {$i < $nSample} {incr i} {
        set d [dist2 $corner [lindex $sampleXYZ $i]]
        if {$d < $best} {
            set best $d
            set bestArc [lindex $sampleArc $i]
        }
    }
    lappend splitArcs $bestArc
    puts [format "corner -> collar arc %.6f   gap %.4f mm" \
        $bestArc [expr {sqrt($best)*1000.0}]]
}

set splitArcs [lsort -real $splitArcs]
puts "split arcs: $splitArcs"

# ----------------------------------------------------------------------
# 3. Dimension the collar, then split at grid indices.
#    split takes a parameter list or -I with grid indices; indices are
#    exact, so dimension first and convert the arc values to indices.
# ----------------------------------------------------------------------

set totalDim 501
$collar setDimension $totalDim
puts "collar dimensioned to $totalDim"

set idxList {}
foreach a $splitArcs {
    set i [expr {int(round($a * ($totalDim - 1))) + 1}]
    if {$i < 2} { set i 2 }
    if {$i > $totalDim - 1} { set i [expr {$totalDim - 1}] }
    lappend idxList $i
}
set idxList [lsort -integer -unique $idxList]
puts "split indices: $idxList"

if {[llength $idxList] != 4} {
    puts "ERROR: split indices collapsed to [llength $idxList]"
    return
}

if {[catch {$collar split -I $idxList} res]} {
    puts "split -I FAILED: $res"
    return
}

set pieces $res
puts "split into [llength $pieces] pieces"
foreach p $pieces { puts "  [$p getName]  dim=[$p getDimension]  len=[$p getLength -arc 1.0]" }

# ----------------------------------------------------------------------
# 4. Match dimensions: each collar piece takes the dimension of the
#    footprint segment whose midpoint it is closest to.
# ----------------------------------------------------------------------

foreach piece $pieces {
    set mid [$piece getXYZ -arc 0.5]
    set best 1e30
    set bestCon ""
    foreach fc $footCons {
        set d [dist2 $mid [$fc getXYZ -arc 0.5]]
        if {$d < $best} {
            set best $d
            set bestCon $fc
        }
    }
    set dim [$bestCon getDimension]
    $piece setDimension $dim
    puts [format "%s -> matches %s, dimension %d" \
        [$piece getName] [$bestCon getName] $dim]
}

puts "done"
