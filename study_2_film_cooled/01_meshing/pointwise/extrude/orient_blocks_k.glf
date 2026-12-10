package require PWI_Glyph 2

# Orient and verify every block in K, for the state where each hole block
# has already been JOINED to the column block above it.
#
# Target convention (4DNS): K increases DOWNWARD.
#   column  - plate-plane column blocks: KMinimum at the freestream top,
#             KMaximum on the plate
#   through - joined hole blocks: KMinimum at the freestream top, the plate
#             at an interior plane k = kplate, KMaximum at the reservoir
#
# Changes made:
#   - K is reversed where the KMinimum face sits BELOW the KMaximum face
#   - if FIX_HANDEDNESS is 1, I is reversed on any block that would still
#     be left-handed. K and J are never touched by this.
# Both are applied in one setOrientation call per block.
#
# Checks, all in the PLANNED frame (after any K flip):
#   every block
#     1. +K points down at stations along the whole block
#     2. end faces where the convention says
#     3. right-handed at a sample of interior points
#   through blocks, additionally
#     4. the plate lies exactly on one constant-k plane, kplate
#     5. kplate equals the column blocks' k-count, so k-stations above
#        the plate line up with the neighbouring column blocks
#     6. z(k) above the plate matches the column blocks' distribution
#     7. the angle K turns through at the plate (the known kink)
#   all blocks
#     8. every block's top face at the same height
#
# DRY_RUN 1  report only
# DRY_RUN 0  apply the K flips (only if every hard check passes)

set DRY_RUN        1
set NAME_PATTERN   "*"
set FIX_HANDEDNESS 1      ;# reverse I on blocks that would be left-handed
set ZTOL         1e-7     ;# plate plane is z = 0
set STRIDE       6        ;# plane checks sample every STRIDE-th point + edges

# ----------------------------------------------------------------------

proc vsub {a b} { list [expr {[lindex $a 0]-[lindex $b 0]}] \
    [expr {[lindex $a 1]-[lindex $b 1]}] [expr {[lindex $a 2]-[lindex $b 2]}] }
proc vdot {a b} { expr {[lindex $a 0]*[lindex $b 0] + \
    [lindex $a 1]*[lindex $b 1] + [lindex $a 2]*[lindex $b 2]} }
proc vcross {a b} {
    lassign $a ax ay az ; lassign $b bx by bz
    list [expr {$ay*$bz-$az*$by}] [expr {$az*$bx-$ax*$bz}] [expr {$ax*$by-$ay*$bx}]
}
proc vnorm {a} { expr {sqrt([vdot $a $a])} }
proc vunit {a} {
    set n [vnorm $a]
    if {$n < 1e-30} { return {0 0 0} }
    list [expr {[lindex $a 0]/$n}] [expr {[lindex $a 1]/$n}] [expr {[lindex $a 2]/$n}]
}

# point in the PLANNED frame (after any K flip and any I reversal)
array set FLIP {} ; array set FLIPI {} ; array set NI {} ; array set NK {}
proc P {blk i j k} {
    global FLIP FLIPI NI NK
    if {$FLIP($blk)}  { set k [expr {$NK($blk) - $k + 1}] }
    if {$FLIPI($blk)} { set i [expr {$NI($blk) - $i + 1}] }
    return [$blk getXYZ -grid [list $i $j $k]]
}
proc Z {blk i j k} { return [lindex [P $blk $i $j $k] 2] }

proc spread {n m} {
    # m roughly even indices in 1..n-1 (usable as forward-difference starts)
    set out {}
    for {set q 0} {$q < $m} {incr q} {
        set v [expr {1 + int(double($q) * ($n - 2) / max(1, $m - 1))}]
        lappend out $v
    }
    return [lsort -integer -unique $out]
}
proc samplePts {n stride} {
    set out [list 1 $n]
    for {set v 1} {$v <= $n} {incr v $stride} { lappend out $v }
    return [lsort -integer -unique $out]
}

# ----------------------------------------------------------------------
# classify and decide flips
# ----------------------------------------------------------------------

set blocks {}
foreach blk [pw::Grid getAll -type pw::Block] {
    if {![string match $NAME_PATTERN [$blk getName]]} { continue }
    if {![$blk isOfType pw::BlockStructured]} { continue }
    lappend blocks $blk
}

array set KIND {}
foreach blk $blocks {
    lassign [$blk getDimensions] ni nj nk
    set ic [expr {($ni+1)/2}] ; set jc [expr {($nj+1)/2}]
    set z1 [lindex [$blk getXYZ -grid [list $ic $jc 1]]   2]
    set zn [lindex [$blk getXYZ -grid [list $ic $jc $nk]] 2]
    set FLIP($blk)  [expr {$z1 < $zn}]
    set FLIPI($blk) 0
    set NI($blk) $ni
    set NK($blk) $nk
    set zlo [expr {min($z1, $zn)}] ; set zhi [expr {max($z1, $zn)}]
    if {$zlo < -$ZTOL && $zhi > $ZTOL} {
        set KIND($blk) through
    } elseif {$zlo >= -$ZTOL} {
        set KIND($blk) column
    } else {
        set KIND($blk) holeonly
    }
}

# I reversal: measure handedness at the block centre with the K flip in
# place; reverse I where it is left-handed
foreach blk $blocks {
    lassign [$blk getDimensions] ni nj nk
    set ic [expr {($ni+1)/2}] ; set jc [expr {($nj+1)/2}] ; set kc [expr {($nk+1)/2}]
    set p0 [P $blk $ic $jc $kc]
    set ei [vsub [P $blk [expr {$ic+1}] $jc $kc] $p0]
    set ej [vsub [P $blk $ic [expr {$jc+1}] $kc] $p0]
    set ek [vsub [P $blk $ic $jc [expr {$kc+1}]] $p0]
    if {[vdot [vcross $ei $ej] $ek] < 0.0 && $FIX_HANDEDNESS} {
        set FLIPI($blk) 1
    }
}

# reference column k-count, top height and z(k)
set colNk "" ; set colRef "" ; set topZ {}
foreach blk $blocks {
    if {$KIND($blk) ne "column"} { continue }
    lassign [$blk getDimensions] ni nj nk
    if {$colNk eq ""} { set colNk $nk ; set colRef $blk }
}

set hard 0 ; set soft 0

# ----------------------------------------------------------------------
# per-block checks
# ----------------------------------------------------------------------

foreach blk $blocks {
    set nm [$blk getName]
    lassign [$blk getDimensions] ni nj nk
    set flip $FLIP($blk)
    set kind $KIND($blk)
    set ic [expr {($ni+1)/2}] ; set jc [expr {($nj+1)/2}]

    puts ""
    puts [format "%-22s %-8s dims %d %d %d   %s   %s" $nm $kind $ni $nj $nk \
        [expr {$flip ? "K UP -> reverse K" : "K down"}] \
        [expr {$FLIPI($blk) ? "left-handed -> reverse I" : "handedness ok"}]]

    if {$kind eq "holeonly"} {
        puts "  FAIL - lies entirely below the plate: not joined to a column block?"
        incr hard
        continue
    }

    # 1. K direction along the whole block
    set kzMax -2.0 ; set kzMin 2.0
    foreach k [spread $nk 12] {
        set ek [vunit [vsub [P $blk $ic $jc [expr {$k+1}]] [P $blk $ic $jc $k]]]
        set kz [lindex $ek 2]
        if {$kz > $kzMax} { set kzMax $kz }
        if {$kz < $kzMin} { set kzMin $kz }
    }
    set ok1 [expr {$kzMax < 0.0}]
    puts [format "  1. +K z over 12 stations: %+.2f to %+.2f   %s" $kzMin $kzMax \
        [expr {$ok1 ? "ok" : "FAIL - K turns upward somewhere"}]]
    if {!$ok1} { incr hard }

    # 2. end faces
    set zK1 [Z $blk $ic $jc 1]
    set zKn [Z $blk $ic $jc $nk]
    lappend topZ [list $nm $zK1]
    if {$kind eq "column"} {
        set ok2 [expr {abs($zKn) < $ZTOL && $zK1 > $ZTOL}]
        set want "KMin at top, KMax on the plate"
    } else {
        set ok2 [expr {$zK1 > $ZTOL && $zKn < -$ZTOL}]
        set want "KMin at top, KMax at the reservoir"
    }
    puts [format "  2. KMin z %+.6f   KMax z %+.6f   %s" $zK1 $zKn \
        [expr {$ok2 ? "ok" : "FAIL - expected $want"}]]
    if {!$ok2} { incr hard }

    # through blocks: find the plate plane
    set kplate ""
    if {$kind eq "through"} {
        for {set k 1} {$k <= $nk} {incr k} {
            if {abs([Z $blk $ic $jc $k]) < $ZTOL} { set kplate $k ; break }
        }
    }

    # 3. handedness, sampling both sides of the plate for through blocks
    if {$kind eq "through" && $kplate ne ""} {
        set ks [lsort -integer -unique [list 2 [expr {max(2,$kplate/2)}] \
            [expr {max(2,$kplate-1)}] [expr {min($nk-1,$kplate+1)}] \
            [expr {($kplate+$nk)/2}] [expr {$nk-1}]]]
    } else {
        set ks [lsort -integer -unique [list 2 [expr {($nk+1)/2}] [expr {$nk-1}]]]
    }
    set is [lsort -integer -unique [list 2 $ic [expr {$ni-1}]]]
    set js [lsort -integer -unique [list 2 $jc [expr {$nj-1}]]]
    set tmin 2.0 ; set tmax -2.0 ; set nsamp 0
    foreach i $is { foreach j $js { foreach k $ks {
        set p0 [P $blk $i $j $k]
        set ei [vunit [vsub [P $blk [expr {$i+1}] $j $k] $p0]]
        set ej [vunit [vsub [P $blk $i [expr {$j+1}] $k] $p0]]
        set ek [vunit [vsub [P $blk $i $j [expr {$k+1}]] $p0]]
        set t [vdot [vcross $ei $ej] $ek]
        if {$t < $tmin} { set tmin $t }
        if {$t > $tmax} { set tmax $t }
        incr nsamp
    } } }
    set ok3 [expr {$tmin > 0.0}]
    puts [format "  3. I x J . K over %d points: %.3f to %.3f   %s" $nsamp $tmin $tmax \
        [expr {$ok3 ? "ok (right-handed)" : "FAIL - left-handed or mixed"}]]
    if {!$ok3} { incr hard }

    if {$kind ne "through"} { continue }

    # 4. plate on one constant-k plane
    if {$kplate eq ""} {
        puts "  4. FAIL - no k-plane at z = 0 found at the block centre"
        incr hard
        continue
    }
    set zdev 0.0
    foreach i [samplePts $ni $STRIDE] {
        foreach j [samplePts $nj $STRIDE] {
            set z [expr {abs([Z $blk $i $j $kplate])}]
            if {$z > $zdev} { set zdev $z }
        }
    }
    set ok4 [expr {$zdev < $ZTOL}]
    puts [format "  4. plate at kplate = %d, max |z| on that plane %.2e   %s" $kplate $zdev \
        [expr {$ok4 ? "ok (whole plane on the plate)" : "FAIL - plate plane is not a single k-plane"}]]
    if {!$ok4} { incr hard }

    # 5. kplate equals the column k-count
    if {$colNk ne ""} {
        set ok5 [expr {$kplate == $colNk}]
        puts [format "  5. kplate %d vs column blocks nk %d   %s" $kplate $colNk \
            [expr {$ok5 ? "ok" : "FAIL - k-stations above the plate won't line up with the columns"}]]
        if {!$ok5} { incr hard }
    }

    # 6. z(k) above the plate matches the column distribution
    if {$colRef ne "" && $kplate == $colNk} {
        lassign [$colRef getDimensions] ci cj ck
        set cic [expr {($ci+1)/2}] ; set cjc [expr {($cj+1)/2}]
        set dmax 0.0
        for {set k 1} {$k <= $kplate} {incr k} {
            set d [expr {abs([Z $blk $ic $jc $k] - [Z $colRef $cic $cjc $k])}]
            if {$d > $dmax} { set dmax $d }
        }
        set ok6 [expr {$dmax < 1e-9}]
        puts [format "  6. z(k) above plate vs %s: max diff %.2e   %s" [$colRef getName] $dmax \
            [expr {$ok6 ? "ok" : "FAIL - different k-distribution above the plate"}]]
        if {!$ok6} { incr hard }
    }

    # 7. the kink at the plate (informational)
    if {$kplate > 1 && $kplate < $nk} {
        set eUp [vunit [vsub [P $blk $ic $jc $kplate] [P $blk $ic $jc [expr {$kplate-1}]]]]
        set eDn [vunit [vsub [P $blk $ic $jc [expr {$kplate+1}]] [P $blk $ic $jc $kplate]]]
        set c [expr {max(-1.0, min(1.0, [vdot $eUp $eDn]))}]
        set ang [expr {acos($c) * 180.0 / acos(-1.0)}]
        puts [format "  7. K turns through %.1f deg at the plate (block centre)   %s" $ang \
            [expr {$ang > 20.0 ? "note - the known k-line kink" : "ok"}]]
        if {$ang > 20.0} { incr soft }
    }
}

# 8. top faces level
puts ""
puts "=== all blocks ==="
set zs {}
foreach t $topZ { lappend zs [lindex $t 1] }
if {[llength $zs] > 0} {
    set zlo [tcl::mathfunc::min {*}$zs] ; set zhi [tcl::mathfunc::max {*}$zs]
    set ok8 [expr {($zhi - $zlo) < 1e-9}]
    puts [format "  8. top faces between z %.6f and %.6f   %s" $zlo $zhi \
        [expr {$ok8 ? "ok (all level)" : "FAIL - top faces at different heights"}]]
    if {!$ok8} { incr hard }
}

set nflip 0 ; set nflipi 0 ; set nthr 0 ; set ncol 0
foreach b $blocks {
    if {$FLIP($b)}  { incr nflip }
    if {$FLIPI($b)} { incr nflipi }
    if {$KIND($b) eq "through"} { incr nthr }
    if {$KIND($b) eq "column"}  { incr ncol }
}
puts ""
puts "=== summary ==="
puts "  column blocks:          $ncol"
puts "  through (hole) blocks:  $nthr   (expected 5)"
puts "  blocks to reverse K:    $nflip"
puts "  blocks to reverse I:    $nflipi"
puts "  hard failures:          $hard"
puts "  notes:                  $soft"

if {$DRY_RUN} {
    puts ""
    puts "dry run - nothing changed. Set DRY_RUN 0 to apply."
    return
}
if {$hard > 0} {
    puts "STOPPING - hard failures; nothing changed"
    return
}

puts ""
foreach blk $blocks {
    if {!$FLIP($blk) && !$FLIPI($blk)} { continue }
    set fI [expr {$FLIPI($blk) ? "IMaximum" : "IMinimum"}]
    set fK [expr {$FLIP($blk)  ? "KMaximum" : "KMinimum"}]
    set done 0
    foreach form [list [list $fI JMinimum $fK] [list [list $fI JMinimum $fK]]] {
        if {![catch {eval [linsert $form 0 $blk setOrientation]} err]} {
            set done 1 ; break
        }
    }
    if {!$done} {
        puts "  [$blk getName]: setOrientation rejected: $err"
        catch {$blk setOrientation} usage
        puts "  usage reported by Pointwise: $usage"
        puts "  STOPPING - paste this output so the call can be corrected"
        return
    }
    puts "  [$blk getName]: [expr {$FLIP($blk) ? {K reversed } : {}}][expr {$FLIPI($blk) ? {I reversed} : {}}]"
}
puts "done - re-run with DRY_RUN 1 to confirm: no flips left, no failures"
