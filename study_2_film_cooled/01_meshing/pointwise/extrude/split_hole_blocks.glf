package require PWI_Glyph 2

# Split every joined hole block into three along K, or rejoin them.
#
#   <name>-fs    freestream column   (top    -> plate)
#   <name>-dif   diffuser            (plate  -> junction)
#   <name>-met   metering hole       (junction -> reservoir)
#
# Why: with the regions as separate blocks, each has its own k-edges and
# can be dimensioned and distributed independently. Redistributing the
# freestream then only re-initialises freestream blocks, which protects
# the MATLAB-built interior in the hole.
#
# ktip  - found as the k-plane lying on the plate (z = 0)
# kjunc - found as the sharpest kink along the k-lines below the plate:
#         the wall turns abruptly (~7 deg) where the diffuser starts, while
#         everything else bends smoothly. Set KJUNC to override.
#
# MODE split   split the "through" blocks
# MODE join    rejoin -fs / -dif / -met triples into one block each
# DRY_RUN 1    report only

set MODE    split
set DRY_RUN 0
set KJUNC   0        ;# 0 = auto-detect
set ZTOL    1e-7

# ---------------------------------------------------------------------------

proc vsub {a b} { list [expr {[lindex $a 0]-[lindex $b 0]}] \
    [expr {[lindex $a 1]-[lindex $b 1]}] [expr {[lindex $a 2]-[lindex $b 2]}] }
proc vdot {a b} { expr {[lindex $a 0]*[lindex $b 0] + \
    [lindex $a 1]*[lindex $b 1] + [lindex $a 2]*[lindex $b 2]} }
proc vnorm {a} { expr {sqrt([vdot $a $a])} }
proc vunit {a} {
    set n [vnorm $a]
    if {$n < 1e-30} { return {0 0 0} }
    list [expr {[lindex $a 0]/$n}] [expr {[lindex $a 1]/$n}] [expr {[lindex $a 2]/$n}]
}
proc P {blk i j k} { return [$blk getXYZ -grid [list $i $j $k]] }

# region of a block from its end faces (K runs downward)
proc regionOf {blk} {
    global ZTOL
    lassign [$blk getDimensions] ni nj nk
    set ic [expr {($ni+1)/2}] ; set jc [expr {($nj+1)/2}]
    set z1 [lindex [P $blk $ic $jc 1] 2]
    set zn [lindex [P $blk $ic $jc $nk] 2]
    if {$z1 > $ZTOL && $zn < -$ZTOL}              { return through }
    if {$z1 > $ZTOL && abs($zn) < $ZTOL}          { return fs }
    if {abs($z1) < $ZTOL && $zn < -$ZTOL}         { return dif }
    if {$z1 < -$ZTOL && $zn < -$ZTOL}             { return met }
    return other
}

proc findKtip {blk} {
    global ZTOL
    lassign [$blk getDimensions] ni nj nk
    set ic [expr {($ni+1)/2}] ; set jc [expr {($nj+1)/2}]
    for {set k 1} {$k <= $nk} {incr k} {
        if {abs([lindex [P $blk $ic $jc $k] 2]) < $ZTOL} { return $k }
    }
    return ""
}

# sharpest kink below the plate along the corner and mid-edge k-lines
proc findKjunc {blk ktip} {
    lassign [$blk getDimensions] ni nj nk
    set lines {}
    foreach i [list 1 [expr {($ni+1)/2}] $ni] {
        foreach j [list 1 [expr {($nj+1)/2}] $nj] {
            if {$i == ($ni+1)/2 && $j == ($nj+1)/2} { continue }
            lappend lines [list $i $j]
        }
    }
    set best 0.0 ; set bestK ""
    foreach ln $lines {
        lassign $ln i j
        set dPrev ""
        for {set k [expr {$ktip + 1}]} {$k < $nk} {incr k} {
            set d [vunit [vsub [P $blk $i $j [expr {$k+1}]] [P $blk $i $j $k]]]
            if {$dPrev ne ""} {
                set c [expr {max(-1.0, min(1.0, [vdot $d $dPrev]))}]
                set ang [expr {acos($c)*180.0/acos(-1.0)}]
                if {$ang > $best} { set best $ang ; set bestK $k }
            }
            set dPrev $d
        }
    }
    return [list $bestK $best]
}

set blocks {}
foreach b [pw::Grid getAll -type pw::Block] {
    if {[$b isOfType pw::BlockStructured]} { lappend blocks $b }
}

# ---------------------------------------------------------------------------
if {$MODE eq "split"} {
    set thr {}
    foreach b $blocks { if {[regionOf $b] eq "through"} { lappend thr $b } }
    puts "through blocks found: [llength $thr]"
    if {[llength $thr] == 0} { puts "nothing to split" ; return }

    set ktips {} ; set kj {}
    foreach b $thr {
        set kt [findKtip $b]
        lassign [findKjunc $b $kt] kjb ang
        lappend ktips $kt
        lappend kj $kjb
        puts [format "  %-20s dims %-14s ktip %s   sharpest kink at k = %s (%.2f deg)" \
            [$b getName] [$b getDimensions] $kt $kjb $ang]
    }
    set ktU [lsort -integer -unique $ktips]
    if {[llength $ktU] != 1} {
        puts "ERROR: blocks disagree on ktip ($ktU) - stopping"
        return
    }
    set ktip $ktU
    # consensus junction: most common detected value
    set kjunc $KJUNC
    if {$kjunc == 0} {
        array set cnt {}
        foreach v $kj { if {$v ne ""} { incr cnt($v) } }
        set bestV "" ; set bestC 0
        foreach v [array names cnt] { if {$cnt($v) > $bestC} { set bestC $cnt($v) ; set bestV $v } }
        set kjunc $bestV
        puts "junction: k = $kjunc (agreed by $bestC of [llength $thr] blocks)"
        if {$bestC < [llength $thr]} {
            puts "WARNING: not all blocks agree on the junction - check before applying, or set KJUNC"
        }
    } else {
        puts "junction: k = $kjunc (override)"
    }
    puts "ktip = $ktip   ->  freestream 1..$ktip, diffuser $ktip..$kjunc, metering $kjunc..end"

    if {$DRY_RUN} { puts "dry run - nothing split. Set DRY_RUN 0 to apply." ; return }

    foreach b $thr {
        set base [$b getName]
        set pieces ""
        set tried {}
        foreach form [list [list -K [list $ktip $kjunc]] [list -K $ktip $kjunc] [list [list $ktip $kjunc]]] {
            if {![catch {eval [linsert $form 0 $b split]} res]} { set pieces $res ; break }
            lappend tried $res
        }
        if {$pieces eq ""} {
            puts "  $base: split rejected: [lindex $tried 0]"
            catch {$b split} usage
            puts "  usage reported by Pointwise: $usage"
            puts "  STOPPING - paste this output so the call can be corrected"
            return
        }
        foreach pc $pieces {
            set r [regionOf $pc]
            if {$r in {fs dif met}} { catch {$pc setName "$base-$r"} }
            puts [format "    %-24s %-4s dims %s" [$pc getName] $r [$pc getDimensions]]
        }
    }
    puts "done"
    return
}

# ---------------------------------------------------------------------------
if {$MODE eq "join"} {
    # face centre helper
    proc faceCentre {blk k} {
        lassign [$blk getDimensions] ni nj nk
        if {$k eq "end"} { set k $nk }
        return [P $blk [expr {($ni+1)/2}] [expr {($nj+1)/2}] $k]
    }
    set fs {} ; set dif {} ; set met {}
    foreach b $blocks {
        switch [regionOf $b] { fs { lappend fs $b } dif { lappend dif $b } met { lappend met $b } }
    }
    set triples {}
    foreach d $dif {
        set top [faceCentre $d 1] ; set bot [faceCentre $d end]
        set f "" ; set m ""
        foreach c $fs  { if {[vnorm [vsub [faceCentre $c end] $top]] < 1e-9} { set f $c } }
        foreach c $met { if {[vnorm [vsub [faceCentre $c 1] $bot]] < 1e-9} { set m $c } }
        if {$f eq "" || $m eq ""} {
            puts "  [$d getName]: could not find its freestream/metering partners"
            continue
        }
        lappend triples [list $f $d $m]
        puts "  [$f getName] + [$d getName] + [$m getName]"
    }
    if {$DRY_RUN} { puts "dry run - nothing joined. Set DRY_RUN 0 to apply." ; return }

    foreach t $triples {
        lassign $t f d m
        set base [regsub -- {-dif$} [$d getName] ""]
        set out ""
        foreach cmd {pw::BlockStructured pw::Block} {
            if {![catch {$cmd join [list $f $d $m]} res]} { set out $res ; break }
        }
        if {$out eq ""} {
            puts "  join rejected for $base: $res"
            puts "  use Edit -> Join on these three blocks instead"
            continue
        }
        catch {[lindex $out 0] setName $base}
        puts "  joined -> [[lindex $out 0] getName]  dims [[lindex $out 0] getDimensions]"
    }
    puts "done"
}
