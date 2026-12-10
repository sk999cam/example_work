package require PWI_Glyph 2
pw::Script loadTk

# ===========================================================================
# K distribution - three regions
#
#   freestream  top      -> plate       (-fs  blocks)
#   diffuser    plate    -> junction    (-dif blocks)
#   metering    junction -> reservoir   (-met blocks)
#
# Needs the hole blocks split by region first (split_hole_blocks.glf,
# MODE split). Refuses to apply while unsplit "through" blocks exist.
#
# Per region: point count N, distribution type, and a spacing at each end.
# Each end has a "free" tick (no constraint) and a LOGARITHMIC slider,
# from 1e-4 mm up to COARSE x the region's uniform spacing. "uniform"
# frees both ends. Plate and junction spacings can be linked across
# neighbouring regions for continuity.
#
# Types:
#   Tanh      Pointwise native. Preview exact (Vinokur).
#   MRQS      Pointwise native. Preview approximated by Tanh.
#   Geometric Pointwise native. Preview exact with one end set,
#             approximated with both ends set.
#   Capped    geometric growth at ratio r away from each fine end, held at
#             a constant spacing (the cap) once reached - fine at the wall,
#             uniform in the freestream. Computed here and applied as an
#             explicit (General) distribution. If r is too small to fill the
#             length, r is raised and the readout says so.
# "(approx)" marks previews that are approximations. Verify reports the
# spacings actually in the mesh.
#
# Each block's k-edges are found from the block itself: the connector
# joining corner (i,j,1) to (i,j,nk). So every along-k line is included,
# the hole's internal core and diagonal edges too, and the upper end of
# every connector is known regardless of its direction.
#
# HOLE REGIONS: applying them re-initialises the diffuser and metering
# blocks by interpolation, replacing the MATLAB interior; wall faces may
# leave the curved CAD wall. "Export spec" writes the settings for the
# MATLAB builder instead. Use that for anything final.
#
# Save before applying.
# ===========================================================================

# ---- appearance -----------------------------------------------------------
set UI_SCALE 1.5
foreach f {TkDefaultFont TkTextFont TkFixedFont TkHeadingFont TkMenuFont
           TkCaptionFont TkSmallCaptionFont TkIconFont TkTooltipFont} {
    if {[catch {font configure $f -size} sz]} { continue }
    font configure $f -size [expr {int(round($sz * $UI_SCALE))}]
}

# ---- settings -------------------------------------------------------------
set ZTOL    1e-7
set PTOL    1e-9
set SPEC    "kdist_hole.txt"
set SLMIN   1e-5      ;# slider floor in mm (editable in the window)
set COARSE  20.0      ;# slider ceiling: COARSE x uniform spacing, longest edge (editable)
set LOGMIN  [expr {log10($SLMIN)}]

# ---- state ----------------------------------------------------------------
array set G {
    fs,N 300    fs,type Tanh   fs,uni 0
    fs,up 0.35  fs,upFree 1    fs,lo 0.13  fs,loFree 0
    dif,N 100   dif,type Tanh  dif,uni 0
    dif,up 0.13 dif,upFree 0   dif,lo 0.05 dif,loFree 0
    met,N 80    met,type Tanh  met,uni 0
    met,up 0.05 met,upFree 0   met,lo 1.0  met,loFree 1
}
foreach r {fs dif met} {
    foreach e {up lo} { set G($r,${e}Log) 0.0 }
    set G($r,lmax) 1.0
    set G($r,ratio) 1.05     ;# growth ratio for the Capped type
    set G($r,info) ""        ;# readout notes (cap, raised ratio)
}

array set LBL {
    fs,title  "Freestream  (top -> plate)"        fs,up  top       fs,lo  plate
    dif,title "Diffuser  (plate -> junction)"     dif,up plate     dif,lo junction
    met,title "Metering  (junction -> reservoir)" met,up junction  met,lo reservoir
}
set linkPlate 1 ; set linkJunc 1
array set SAVED {}
array set REG {}
foreach r {fs dif met} { set REG($r,blocks) {} ; set REG($r,edges) {} ; set REG($r,L) {} }
set haveThrough 0
set CLOSING 0
set BUSY    0
set PLOTMODE spacing    ;# spacing (log, mm) | position (fraction of region length)

# distribution types this build offers
set TYPES {}
foreach t {Tanh MRQS Geometric} {
    if {[llength [info commands ::pw::Distribution$t]] > 0} { lappend TYPES $t }
}
if {[llength $TYPES] == 0} { set TYPES {Tanh MRQS Geometric} }
lappend TYPES Capped

# ===========================================================================
# helpers
# ===========================================================================

proc glog {msg} {
    if {$::CLOSING || ![winfo exists .log]} { return }
    .log insert end "$msg\n" ; .log see end
    update idletasks
}

proc vsub {a b} { list [expr {[lindex $a 0]-[lindex $b 0]}] \
    [expr {[lindex $a 1]-[lindex $b 1]}] [expr {[lindex $a 2]-[lindex $b 2]}] }
proc vnorm {a} { expr {sqrt(pow([lindex $a 0],2)+pow([lindex $a 1],2)+pow([lindex $a 2],2))} }
proc P {blk i j k} { return [$blk getXYZ -grid [list $i $j $k]] }

proc regionOf {blk} {
    global ZTOL
    lassign [$blk getDimensions] ni nj nk
    set ic [expr {($ni+1)/2}] ; set jc [expr {($nj+1)/2}]
    set z1 [lindex [P $blk $ic $jc 1] 2]
    set zn [lindex [P $blk $ic $jc $nk] 2]
    if {$z1 > $ZTOL && $zn < -$ZTOL}      { return through }
    if {$z1 > $ZTOL && abs($zn) < $ZTOL}  { return fs }
    if {abs($z1) < $ZTOL && $zn < -$ZTOL} { return dif }
    if {$z1 < -$ZTOL && $zn < -$ZTOL}     { return met }
    return other
}

# effective spacing in metres at one end; 0 = free
proc eff {r end} {
    global G
    if {$G($r,uni) || $G($r,${end}Free)} { return 0.0 }
    set v $G($r,$end)
    if {![string is double -strict $v] || $v <= 0} { return 0.0 }
    return [expr {$v * 1e-3}]
}

proc ratioOf {r} {
    set q $::G($r,ratio)
    if {![string is double -strict $q] || $q <= 0} { return 1.05 }
    return $q
}

# ===========================================================================
# distribution maths (readout and plot)
# ===========================================================================

proc solveSinh {B} {
    set lo 1e-9 ; set hi 60.0
    for {set it 0} {$it < 80} {incr it} {
        set y [expr {0.5*($lo+$hi)}]
        if {sinh($y)/$y > $B} { set hi $y } else { set lo $y }
    }
    return [expr {0.5*($lo+$hi)}]
}
proc solveSin {B} {
    set lo 1e-9 ; set hi [expr {acos(-1.0) - 1e-9}]
    for {set it 0} {$it < 80} {incr it} {
        set y [expr {0.5*($lo+$hi)}]
        if {sin($y)/$y > $B} { set lo $y } else { set hi $y }
    }
    return [expr {0.5*($lo+$hi)}]
}

proc uniformSp {L n} {
    set d {} ; for {set q 0} {$q < $n} {incr q} { lappend d [expr {double($L)/$n}] } ; return $d
}

# Vinokur tanh, one- or two-sided. d0 upper, d1 lower, 0 = free
proc tanhSp {L n d0 d1} {
    if {$d0 <= 0 && $d1 <= 0} { return [uniformSp $L $n] }
    set xs {}
    if {$d0 > 0 && $d1 > 0} {
        set s0 [expr {$L/($n*$d0)}] ; set s1 [expr {$L/($n*$d1)}]
        set A [expr {sqrt($s0/$s1)}] ; set B [expr {sqrt($s0*$s1)}]
        if {abs($B-1.0) < 1e-9} {
            set kind lin
        } elseif {$B > 1.0} {
            set kind hyp ; set y [solveSinh $B]
        } else {
            set kind trig ; set y [solveSin $B]
        }
        for {set q 0} {$q <= $n} {incr q} {
            set xi [expr {double($q)/$n}]
            switch $kind {
                lin  { set uu $xi }
                hyp  { set uu [expr {0.5*(1.0+tanh($y*($xi-0.5))/tanh($y/2.0))}] }
                trig { set uu [expr {0.5*(1.0+tan($y*($xi-0.5))/tan($y/2.0))}] }
            }
            lappend xs [expr {$L*$uu/($A+(1.0-$A)*$uu)}]
        }
    } else {
        set ds [expr {$d0 > 0 ? $d0 : $d1}]
        if {$ds >= double($L)/$n} { return [uniformSp $L $n] }
        set lo 1e-6 ; set hi 60.0
        for {set it 0} {$it < 80} {incr it} {
            set B [expr {0.5*($lo+$hi)}]
            set f [expr {(1.0+tanh($B*(1.0/$n-1.0))/tanh($B))*$L - $ds}]
            if {$f > 0} { set lo $B } else { set hi $B }
        }
        set B [expr {0.5*($lo+$hi)}]
        set tmp {}
        for {set q 0} {$q <= $n} {incr q} { lappend tmp [expr {(1.0+tanh($B*(double($q)/$n-1.0))/tanh($B))*$L}] }
        if {$d0 > 0} { set xs $tmp } else { foreach x [lreverse $tmp] { lappend xs [expr {$L - $x}] } }
    }
    set d {}
    for {set q 0} {$q < $n} {incr q} { lappend d [expr {[lindex $xs [expr {$q+1}]]-[lindex $xs $q]}] }
    return $d
}

# geometric progression from one end: first spacing d, n cells filling L
proc geomSp {L n d fineUpper} {
    set u [expr {double($L)/$n}]
    if {abs($d - $u) < 1e-12*$L} { return [uniformSp $L $n] }
    set lo 0.3 ; set hi 3.0
    for {set it 0} {$it < 100} {incr it} {
        set q [expr {0.5*($lo+$hi)}]
        set S [expr {abs($q-1.0) < 1e-12 ? $d*$n : $d*(pow($q,$n)-1.0)/($q-1.0)}]
        if {$S > $L} { set hi $q } else { set lo $q }
    }
    set q [expr {0.5*($lo+$hi)}]
    set out {}
    for {set k 0} {$k < $n} {incr k} { lappend out [expr {$d*pow($q,$k)}] }
    if {!$fineUpper} { set out [lreverse $out] }
    return $out
}

# capped geometric: growth ratio q away from each set end, capped.
# returns {spacings note}
proc cappedSp {L n d0 d1 q} {
    if {$d0 <= 0 && $d1 <= 0} { return [list [uniformSp $L $n] ""] }
    set big 1e30
    proc ::capG {k n d0 d1 q} {
        set a [expr {$d0 > 0 ? $d0*pow($q,$k) : 1e30}]
        set b [expr {$d1 > 0 ? $d1*pow($q,$n-1-$k) : 1e30}]
        return [expr {min($a,$b)}]
    }
    proc ::capSum {n d0 d1 q c} {
        set S 0.0
        for {set k 0} {$k < $n} {incr k} { set S [expr {$S + min([capG $k $n $d0 $d1 $q], $c)}] }
        return $S
    }
    set note ""
    # if the uncapped growth can't fill L, raise q until it just does
    if {$q <= 1.0 || [capSum $n $d0 $d1 $q $big] < $L} {
        set lo [expr {max(1.0, $q)}] ; set hi 3.0
        if {[capSum $n $d0 $d1 $hi $big] < $L} { set hi 10.0 }
        for {set it 0} {$it < 80} {incr it} {
            set m [expr {0.5*($lo+$hi)}]
            if {[capSum $n $d0 $d1 $m $big] < $L} { set lo $m } else { set hi $m }
        }
        set q [expr {0.5*($lo+$hi)}]
        set note [format "r raised to %.4f" $q]
        set c $big
    } else {
        # solve the cap so the spacings fill L exactly
        set lo 0.0
        set hi 0.0
        for {set k 0} {$k < $n} {incr k} { set hi [expr {max($hi, [capG $k $n $d0 $d1 $q])}] }
        for {set it 0} {$it < 80} {incr it} {
            set m [expr {0.5*($lo+$hi)}]
            if {[capSum $n $d0 $d1 $q $m] < $L} { set lo $m } else { set hi $m }
        }
        set c [expr {0.5*($lo+$hi)}]
        set note [format "cap %.4g mm" [expr {$c*1e3}]]
    }
    set d {}
    for {set k 0} {$k < $n} {incr k} { lappend d [expr {min([capG $k $n $d0 $d1 $q], $c)}] }
    # tiny rescale so the sum is exactly L
    set S 0.0 ; foreach v $d { set S [expr {$S+$v}] }
    set out {} ; foreach v $d { lappend out [expr {$v*$L/$S}] }
    return [list $out $note]
}

# returns {spacings approx}
proc spacingsFor {type L n d0 d1 {q 1.05}} {
    switch $type {
        Capped {
            lassign [cappedSp $L $n $d0 $d1 $q] d note
            set ::LASTNOTE $note
            return [list $d 0]
        }
        Geometric {
            if {$d0 <= 0 && $d1 <= 0} { return [list [uniformSp $L $n] 0] }
            if {$d0 > 0 && $d1 > 0} {
                set fu [expr {$d0 <= $d1}]
                return [list [geomSp $L $n [expr {$fu ? $d0 : $d1}] $fu] 1]
            }
            if {$d0 > 0} { return [list [geomSp $L $n $d0 1] 0] }
            return [list [geomSp $L $n $d1 0] 0]
        }
        MRQS    { return [list [tanhSp $L $n $d0 $d1] 1] }
        default { return [list [tanhSp $L $n $d0 $d1] 0] }
    }
}

set LASTNOTE ""
proc distStats {type L n d0 d1 {q 1.05}} {
    set ::LASTNOTE ""
    lassign [spacingsFor $type $L $n $d0 $d1 $q] d approx
    set rmax 1.0
    for {set q 1} {$q < [llength $d]} {incr q} {
        set a [lindex $d [expr {$q-1}]] ; set b [lindex $d $q]
        if {$a > 0 && $b > 0} { set r [expr {max($a/$b,$b/$a)}] ; if {$r > $rmax} { set rmax $r } }
    }
    return [list [lindex $d 0] [lindex $d end] $rmax $approx $::LASTNOTE]
}

# ===========================================================================
# scan: blocks by region and their k-edge connectors
# ===========================================================================

proc endpointsOf {con} { list [$con getXYZ -arc 0.0] [$con getXYZ -arc 1.0] }

proc doScan {{quiet 0}} {
    global REG PTOL haveThrough G
    array unset REG
    foreach r {fs dif met} { set REG($r,blocks) {} ; set REG($r,edges) {} ; set REG($r,L) {} }
    set haveThrough 0

    set allCons {}
    foreach c [pw::Grid getAll -type pw::Connector] { lappend allCons [list $c [endpointsOf $c]] }

    foreach blk [pw::Grid getAll -type pw::Block] {
        if {![$blk isOfType pw::BlockStructured]} { continue }
        set r [regionOf $blk]
        if {$r eq "through"} { incr haveThrough ; continue }
        if {$r ni {fs dif met}} { continue }
        lappend REG($r,blocks) $blk
        lassign [$blk getDimensions] ni nj nk
        foreach i [list 1 $ni] {
            foreach j [list 1 $nj] {
                set pU [P $blk $i $j 1] ; set pL [P $blk $i $j $nk]
                set hit ""
                foreach rec $allCons {
                    lassign $rec c ends ; lassign $ends a b
                    if {[vnorm [vsub $a $pU]] < $PTOL && [vnorm [vsub $b $pL]] < $PTOL} { set hit [list $c 1] ; break }
                    if {[vnorm [vsub $b $pU]] < $PTOL && [vnorm [vsub $a $pL]] < $PTOL} { set hit [list $c 0] ; break }
                }
                if {$hit eq ""} {
                    if {!$quiet} { glog "  [$blk getName]: k-edge at ($i,$j) is not a single connector - skipped" }
                    continue
                }
                set seen 0
                foreach e $REG($r,edges) { if {[lindex $e 0] eq [lindex $hit 0]} { set seen 1 ; break } }
                if {!$seen} {
                    lappend REG($r,edges) $hit
                    lappend REG($r,L) [[lindex $hit 0] getLength -arc 1.0]
                }
            }
        }
    }

    foreach r {fs dif met} {
        set ne [llength $REG($r,edges)]
        if {$ne == 0} {
            if {!$quiet} { glog [format "  %-4s none found" $r] }
            continue
        }
        set dims {}
        foreach e $REG($r,edges) { lappend dims [[lindex $e 0] getDimension] }
        set dims [lsort -integer -unique $dims]
        set Ls [lsort -real $REG($r,L)]
        if {!$quiet} {
            glog [format "  %-4s %2d blocks  %3d k-edges  N now %-10s edge length %.4f - %.4f mm" \
                $r [llength $REG($r,blocks)] $ne $dims [expr {[lindex $Ls 0]*1e3}] [expr {[lindex $Ls end]*1e3}]]
            if {[llength $dims] == 1} { set G($r,N) $dims }
        }
    }
    if {$haveThrough > 0 && !$quiet} {
        glog "  $haveThrough unsplit through-block(s) - run split_hole_blocks.glf (MODE split) first."
        glog "  Applying is disabled until then."
    }
    refresh
    if {!$quiet} { meshTotals }
}

# ===========================================================================
# GUI state logic
# ===========================================================================

proc linkVars {} {
    global G linkPlate linkJunc
    if {$linkPlate} { set G(dif,up) $G(fs,lo)  ; set G(dif,upFree) $G(fs,loFree) }
    if {$linkJunc}  { set G(met,up) $G(dif,lo) ; set G(met,upFree) $G(dif,loFree) }
}

proc clampLog {r v} {
    global G LOGMIN
    return [expr {min($G($r,lmax), max($LOGMIN, $v))}]
}

# slider positions follow the mm values
proc syncLogs {} {
    global G
    foreach r {fs dif met} {
        foreach e {up lo} {
            set v $G($r,$e)
            if {[string is double -strict $v] && $v > 0} {
                set G($r,${e}Log) [clampLog $r [expr {log10($v)}]]
            }
        }
    }
}

proc sliderRanges {} {
    global G REG LOGMIN COARSE SLMIN
    if {[string is double -strict $SLMIN] && $SLMIN > 0} { set LOGMIN [expr {log10($SLMIN)}] }
    if {![string is double -strict $COARSE] || $COARSE <= 0} { set c 20.0 } else { set c $COARSE }
    foreach r {fs dif met} {
        set N $G($r,N)
        if {[llength $REG($r,L)] == 0 || ![string is integer -strict $N] || $N < 3} { continue }
        set Lmax [tcl::mathfunc::max {*}$REG($r,L)]
        set G($r,lmax) [expr {log10($c * $Lmax / ($N-1) * 1e3)}]
        if {$G($r,lmax) <= $LOGMIN} { set G($r,lmax) [expr {$LOGMIN + 1.0}] }
        foreach e {up lo} {
            catch {.$r.${e}s configure -from $LOGMIN -to [format %.3f $G($r,lmax)]}
        }
    }
}

proc widgetStates {} {
    global G linkPlate linkJunc
    foreach r {fs dif met} {
        set capOn [expr {!$G($r,uni) && $G($r,type) eq "Capped"}]
        catch {.$r.q configure -state [expr {$capOn ? "normal" : "disabled"}]}
        foreach e {up lo} {
            set on [expr {!$G($r,uni)}]
            set driven 0
            if {$r eq "dif" && $e eq "up" && $linkPlate} { set driven 1 }
            if {$r eq "met" && $e eq "up" && $linkJunc}  { set driven 1 }
            set freeOn [expr {$on && !$driven}]
            set valOn  [expr {$freeOn && !$G($r,${e}Free)}]
            catch {.$r.${e}f configure -state [expr {$freeOn ? "normal" : "disabled"}]}
            catch {.$r.${e}e configure -state [expr {$valOn  ? "normal" : "disabled"}]}
            catch {.$r.${e}s configure -state [expr {$valOn  ? "normal" : "disabled"}]}
        }
    }
}

proc fromSlider {r e args} {
    global G
    if {$::CLOSING || $::BUSY} { return }
    set G($r,$e) [format %.4g [expr {pow(10.0, $G($r,${e}Log))}]]
    refresh
}

proc fromEntry {r e} {
    global G
    if {$::CLOSING || $::BUSY} { return }
    set v $G($r,$e)
    if {[string is double -strict $v] && $v > 0} {
        set G($r,${e}Log) [clampLog $r [expr {log10($v)}]]
    }
    refresh
}

proc toggleUniform {r} {
    global G SAVED
    if {$G($r,uni)} {
        set SAVED($r) [list $G($r,upFree) $G($r,loFree)]
    } elseif {[info exists SAVED($r)]} {
        set G($r,upFree) [lindex $SAVED($r) 0]
        set G($r,loFree) [lindex $SAVED($r) 1]
    }
    refresh
}

proc regionReadout {r} {
    global G REG
    set N $G($r,N)
    if {[llength $REG($r,L)] == 0} { return "no edges" }
    if {![string is integer -strict $N] || $N < 3} { return "(N must be an integer >= 3)" }
    set Ls [lsort -real $REG($r,L)]
    set type [expr {$G($r,uni) ? "Tanh" : $G($r,type)}]
    set out ""
    foreach {tag L} [list short [lindex $Ls 0] long [lindex $Ls end]] {
        lassign [distStats $type $L [expr {$N-1}] [eff $r up] [eff $r lo] [ratioOf $r]] a b rmax approx note
        append out [format "%-5s edge: %s %.4f  %s %.4f mm  max ratio %.4f%s%s     " $tag \
            $::LBL($r,up) [expr {$a*1e3}] $::LBL($r,lo) [expr {$b*1e3}] $rmax \
            [expr {$approx ? " (approx)" : ""}] [expr {$note ne "" ? " \[$note\]" : ""}]]
    }
    return $out
}

proc refresh {args} {
    if {$::CLOSING || $::BUSY} { return }
    set ::BUSY 1
    catch {refreshBody}
    set ::BUSY 0
}

proc refreshBody {} {
    global G
    linkVars
    sliderRanges
    syncLogs
    widgetStates
    foreach r {fs dif met} { catch {.$r.out configure -text [regionReadout $r]} }
    if {[string is integer -strict $G(fs,N)] && [string is integer -strict $G(dif,N)] && [string is integer -strict $G(met,N)]} {
        catch {.kt configure -text [format "after rejoin:  ktip = %d   kjunc = %d   total nk = %d" \
            $G(fs,N) [expr {$G(fs,N)+$G(dif,N)-1}] [expr {$G(fs,N)+$G(dif,N)+$G(met,N)-2}]]}
    }
    drawPlot
}

# ===========================================================================
# live plot: spacing along a representative (mean-length) k-line,
# freestream top -> plate -> junction -> reservoir, log scale
# ===========================================================================

proc drawPlot {} {
    global G REG UI_SCALE
    if {$::CLOSING || ![winfo exists .plot]} { return }
    set c .plot
    $c delete all
    set W [winfo width $c] ; set H [winfo height $c]
    if {$W < 50} { set W [$c cget -width] ; set H [$c cget -height] }
    set ml [expr {int(70*$UI_SCALE)}] ; set mr 20 ; set mt 20 ; set mb [expr {int(34*$UI_SCALE)}]
    array set COL {fs #1f77b4 dif #ff7f0e met #2ca02c}
    array set NAME {fs freestream dif diffuser met metering}

    set segs {}
    foreach r {fs dif met} {
        set N $G($r,N)
        if {[llength $REG($r,L)] == 0 || ![string is integer -strict $N] || $N < 3} { continue }
        set L 0.0 ; foreach x $REG($r,L) { set L [expr {$L + $x}] }
        set L [expr {$L / [llength $REG($r,L)]}]
        set type [expr {$G($r,uni) ? "Tanh" : $G($r,type)}]
        lassign [spacingsFor $type $L [expr {$N-1}] [eff $r up] [eff $r lo] [ratioOf $r]] d approx
        lappend segs [list $r $d $L]
    }
    if {[llength $segs] == 0} { return }

    set total 0
    foreach sg $segs { incr total [llength [lindex $sg 1]] }
    set x0 $ml ; set x1 [expr {$W-$mr}] ; set y0 [expr {$H-$mb}] ; set y1 $mt
    set fx [expr {($x1-$x0)/double($total)}]
    $c create rectangle $x0 $y1 $x1 $y0 -outline #888

    if {$::PLOTMODE eq "position"} {
        # position along each region, 0 at its upper end, 1 at its lower end:
        # this is the curve a "tanh distribution" actually refers to
        set fy [expr {($y0-$y1)}]
        foreach v {0 0.25 0.5 0.75 1} {
            set yy [expr {$y0 - $v*$fy}]
            $c create line $x0 $yy $x1 $yy -fill #e4e4e4
            $c create text [expr {$x0-6}] $yy -anchor e -text $v -font TkSmallCaptionFont
        }
        set q0 0
        foreach sg $segs {
            lassign $sg r d L
            set pts [list [expr {$x0 + $q0*$fx}] $y0] ; set acc 0.0 ; set q $q0
            foreach v $d {
                set acc [expr {$acc + $v}] ; incr q
                lappend pts [expr {$x0 + $q*$fx}] [expr {$y0 - ($acc/$L)*$fy}]
            }
            # uniform reference line for this region
            $c create line [expr {$x0 + $q0*$fx}] $y0 [expr {$x0 + $q*$fx}] $y1 -fill #cccccc -dash {2 3}
            if {[llength $pts] >= 4} { $c create line {*}$pts -fill $COL($r) -width [expr {max(2,int(2*$UI_SCALE))}] }
            if {$q0 > 0} { $c create line [expr {$x0+$q0*$fx}] $y1 [expr {$x0+$q0*$fx}] $y0 -fill #999 -dash {4 3} }
            $c create text [expr {$x0 + ($q0 + [llength $d]/2.0)*$fx}] [expr {$y0+6}] -anchor n \
                -text $NAME($r) -fill $COL($r) -font TkSmallCaptionFont
            set q0 $q
        }
        $c create text [expr {$x1-4}] [expr {$y1+4}] -anchor ne -font TkSmallCaptionFont -fill #555 \
            -text "position within each region vs k (dashed grey = uniform), top -> reservoir"
        return
    }

    set all {}
    foreach sg $segs { foreach v [lindex $sg 1] { lappend all [expr {$v*1e3}] } }
    set lmin [expr {log10([tcl::mathfunc::min {*}$all])}]
    set lmax [expr {log10([tcl::mathfunc::max {*}$all])}]
    if {$lmax - $lmin < 0.2} { set lmin [expr {$lmin - 0.1}] ; set lmax [expr {$lmax + 0.1}] }
    set lmin [expr {floor($lmin*10)/10.0}] ; set lmax [expr {ceil($lmax*10)/10.0}]
    set fy [expr {($y0-$y1)/($lmax-$lmin)}]

    for {set ex [expr {int(floor($lmin))}]} {$ex <= int(ceil($lmax))} {incr ex} {
        foreach m {1 2 5} {
            set v [expr {$m * pow(10,$ex)}] ; set lv [expr {log10($v)}]
            if {$lv < $lmin || $lv > $lmax} { continue }
            set yy [expr {$y0 - ($lv-$lmin)*$fy}]
            $c create line $x0 $yy $x1 $yy -fill #e4e4e4
            $c create text [expr {$x0-6}] $yy -anchor e -text [format %g $v] -font TkSmallCaptionFont
        }
    }
    $c create text 8 [expr {($y0+$y1)/2}] -anchor w -text "mm" -font TkSmallCaptionFont

    set q0 0
    foreach sg $segs {
        lassign $sg r d L
        set pts {} ; set q $q0
        foreach v $d {
            lappend pts [expr {$x0 + ($q+0.5)*$fx}] [expr {$y0 - (log10($v*1e3)-$lmin)*$fy}]
            incr q
        }
        if {[llength $pts] >= 4} { $c create line {*}$pts -fill $COL($r) -width [expr {max(2,int(2*$UI_SCALE))}] }
        if {$q0 > 0} { $c create line [expr {$x0+$q0*$fx}] $y1 [expr {$x0+$q0*$fx}] $y0 -fill #999 -dash {4 3} }
        $c create text [expr {$x0 + ($q0 + [llength $d]/2.0)*$fx}] [expr {$y0+6}] -anchor n \
            -text $NAME($r) -fill $COL($r) -font TkSmallCaptionFont
        set q0 $q
    }
    $c create text [expr {$x1-4}] [expr {$y1+4}] -anchor ne -font TkSmallCaptionFont -fill #555 \
        -text "cell spacing (log) along k, mean-length edge, top -> reservoir"
}

# ===========================================================================
# apply
# ===========================================================================

proc setSpacing {dist which v} {
    if {[catch {$dist set${which}Spacing $v} e1]} {
        if {[catch {[$dist get${which}Spacing] setValue $v} e2]} {
            error "could not set $which spacing: $e1 / $e2"
        }
    }
}

proc fmtSp {v} { return [expr {$v > 0 ? [format "%.4g mm" [expr {$v*1e3}]] : "free"}] }

# points in a region's blocks, now and after the change
proc regionPoints {r} {
    global G REG
    set now 0 ; set after 0
    foreach b $REG($r,blocks) {
        lassign [$b getDimensions] ni nj nk
        incr now   [expr {wide($ni)*$nj*$nk}]
        incr after [expr {wide($ni)*$nj*$G($r,N)}]
    }
    return [list $now $after [llength $REG($r,blocks)]]
}

proc busyTitle {msg} {
    catch {wm title . "K distribution - $msg"}
    catch {. configure -cursor watch}
    update idletasks
}
proc idleTitle {} {
    catch {wm title . "K distribution - freestream / diffuser / metering"}
    catch {. configure -cursor {}}
    update idletasks
}

proc applyRegion {r} {
    global G REG
    set edges $REG($r,edges)
    if {[llength $edges] == 0} { glog "  $r: no edges" ; return 1 }
    set t0 [clock milliseconds]
    set ne [llength $edges] ; set ie 0
    set N $G($r,N)
    set up [eff $r up] ; set lo [eff $r lo]
    set type [expr {$G($r,uni) ? "Tanh" : $G($r,type)}]
    set cons {} ; foreach e $edges { lappend cons [lindex $e 0] }
    set mode ""
    if {[catch {pw::Application begin Modify $cons} mode]} { glog "  (Modify mode unavailable: $mode)" ; set mode "" }
    foreach e $edges {
        lassign $e con upperIsBegin
        incr ie
        if {$ie % 10 == 0 || $ie == $ne} {
            busyTitle "$r: edge $ie of $ne"
            glog [format "    %s: %d / %d edges set  (%.1f s)" $r $ie $ne [expr {([clock milliseconds]-$t0)/1000.0}]]
        }
        catch {$con removeAllBreakPoints}
        set b [expr {$upperIsBegin ? $up : $lo}]
        set f [expr {$upperIsBegin ? $lo : $up}]
        if {[catch {
            $con setDimension $N
            if {$type eq "Capped"} {
                # spacings for THIS edge's length, upper end first
                set L [$con getLength -arc 1.0]
                lassign [cappedSp $L [expr {$N-1}] $up $lo [ratioOf $r]] sp note
                set pts [list {0 0 0}] ; set acc 0.0
                foreach v $sp { set acc [expr {$acc + $v}] ; lappend pts [list [expr {$acc/$L}] 0 0] }
                if {!$upperIsBegin} {
                    set rev {}
                    foreach p [lreverse $pts] { lappend rev [list [expr {1.0 - [lindex $p 0]}] 0 0] }
                    set pts $rev
                }
                set d ""
                foreach form [list [list $pts] [list [list $pts]]] {
                    if {![catch {eval [linsert $form 0 pw::DistributionGeneral create]} d]} { break }
                    set d ""
                }
                if {$d eq ""} { error "pw::DistributionGeneral create rejected the point list" }
                if {[catch {$con replaceDistribution 1 $d}]} { $con setDistribution 1 $d }
            } else {
                set d [pw::Distribution$type create]
                if {[catch {$con replaceDistribution 1 $d}]} { $con setDistribution 1 $d }
                set dist [$con getDistribution 1]
                if {$b > 0} { setSpacing $dist Begin $b }
                if {$f > 0} { setSpacing $dist End   $f }
            }
        } err]} {
            glog "  $r: FAILED on [$con getName] ($type): $err"
            if {$mode ne ""} { $mode abort }
            glog "  rolled back - paste this log so the call can be corrected"
            return 0
        }
    }
    if {$mode ne ""} {
        glog "    $r: committing - Pointwise now re-initialises the affected domains and blocks."
        glog "    This is the slow part for large blocks; the window will not respond until it finishes."
        busyTitle "$r: committing (Pointwise is re-initialising blocks)"
        set tc [clock milliseconds]
        if {[catch {$mode end} err]} { idleTitle ; glog "  $r: could not commit: $err" ; return 0 }
        glog [format "    %s: commit took %.1f s" $r [expr {([clock milliseconds]-$tc)/1000.0}]]
    }
    idleTitle
    glog [format "  %s: total %.1f s" $r [expr {([clock milliseconds]-$t0)/1000.0}]]
    glog "    note: Pointwise rebuilds the block interiors lazily, on first access."
    glog "    The first Examine / export / save that touches them will take a while."
    if {$type eq "Capped"} { set type [format "Capped (r %.4g)" [ratioOf $r]] }
    glog [format "  %s: applied N = %d, %s, %s %s, %s %s  to %d k-edges" $r $N $type \
        $::LBL($r,up) [fmtSp $up] $::LBL($r,lo) [fmtSp $lo] [llength $edges]]
    return 1
}

proc guard {} {
    global haveThrough G
    if {$haveThrough > 0} { glog "Not applied: unsplit through-blocks exist. Run split_hole_blocks.glf first." ; return 0 }
    foreach r {fs dif met} {
        if {![string is integer -strict $G($r,N)] || $G($r,N) < 3} { glog "Not applied: $r N must be an integer >= 3" ; return 0 }
        if {!$G($r,uni) && $G($r,type) eq "Capped" && (![string is double -strict $G($r,ratio)] || $G($r,ratio) <= 1.0)} {
            glog "Not applied: $r growth r must be a number > 1" ; return 0
        }
        foreach e {up lo} {
            if {$G($r,uni) || $G($r,${e}Free)} { continue }
            if {![string is double -strict $G($r,$e)] || $G($r,$e) <= 0} {
                glog "Not applied: $r $::LBL($r,$e) spacing must be > 0 (or tick free)" ; return 0
            }
        }
    }
    return 1
}

proc doApplyFs {} {
    if {![guard]} { return }
    refresh
    lassign [regionPoints fs] now after nb
    set a [tk_messageBox -parent . -type okcancel -icon question -title "Apply freestream" -message \
        [format "Re-initialise %d freestream blocks:\n  %.1f M points now  ->  %.1f M points after.\n\nFor tens of millions of points this can take minutes, during which Pointwise and this window will not respond. Save first.\n\nApply?" \
            $nb [expr {$now/1e6}] [expr {$after/1e6}]]]
    if {$a ne "ok"} { glog "freestream apply cancelled" ; return }
    glog "--- freestream ---"
    if {[applyRegion fs]} {
        glog "  verifying..."
        busyTitle "verifying"
        doVerify
        idleTitle
    }
}

proc doApplyHole {} {
    if {![guard]} { return }
    set a [tk_messageBox -parent . -type okcancel -icon warning -title "Apply hole regions" -message \
        "This re-initialises the diffuser and metering blocks by interpolation.\n\nThe MATLAB-built interior will be replaced, and wall faces may leave the curved CAD wall in the diffuser.\n\nFor a final mesh, use 'Export spec' and rebuild with the MATLAB builder instead.\n\nApply anyway?"]
    if {$a ne "ok"} { glog "hole apply cancelled" ; return }
    refresh
    glog "--- diffuser ---" ; if {![applyRegion dif]} { return }
    glog "--- metering ---" ; if {![applyRegion met]} { return }
    holeCheck
    doVerify
}

proc holeCheck {} {
    global REG
    if {[catch {pw::Examine create BlockJacobian} ex]} { return }
    foreach r {dif met} {
        foreach b $REG($r,blocks) {
            $ex removeAll ; $ex addEntity $b ; $ex examine
            set mn [$ex getMinimum] ; set mx [$ex getMaximum]
            glog [format "  %-20s Jacobian %.3e .. %.3e  %s" [$b getName] $mn $mx \
                [expr {$mn*$mx > 0 ? "ok" : "SIGN CHANGE - folded"}]]
        }
    }
    $ex delete
}

# ===========================================================================
# verify, totals, export
# ===========================================================================

proc meshTotals {} {
    set pts 0 ; set cells 0 ; set nb 0
    array set rp {fs 0 dif 0 met 0 through 0 other 0}
    foreach b [pw::Grid getAll -type pw::Block] {
        if {![$b isOfType pw::BlockStructured]} { continue }
        lassign [$b getDimensions] ni nj nk
        set np [expr {wide($ni)*$nj*$nk}]
        incr pts $np ; incr cells [expr {wide($ni-1)*($nj-1)*($nk-1)}] ; incr nb
        set r [regionOf $b] ; if {![info exists rp($r)]} { set r other }
        incr rp($r) $np
    }
    glog [format "  TOTAL  %d blocks   %d points (%.3f M)   %d cells (%.3f M)" \
        $nb $pts [expr {$pts/1e6}] $cells [expr {$cells/1e6}]]
    glog [format "         freestream %.3f M   diffuser %.3f M   metering %.3f M   unsplit %.3f M   other %.3f M" \
        [expr {$rp(fs)/1e6}] [expr {$rp(dif)/1e6}] [expr {$rp(met)/1e6}] [expr {$rp(through)/1e6}] [expr {$rp(other)/1e6}]]
    catch {.tot configure -text [format "total: %d points (%.3f M)   %d cells (%.3f M)   %d blocks" \
        $pts [expr {$pts/1e6}] $cells [expr {$cells/1e6}] $nb]}
}

proc doVerify {} {
    global REG
    doScan 1
    set ok 1
    foreach {r label} {fs freestream dif diffuser met metering} {
        set nks {}
        foreach b $REG($r,blocks) { lappend nks [lindex [$b getDimensions] 2] }
        set nks [lsort -integer -unique $nks]
        glog "  verify $label: block nk = $nks"
        if {[llength $nks] > 1} { set ok 0 }
    }
    # Station check from the k-EDGE CONNECTORS, not from block interiors.
    # After a change Pointwise re-initialises blocks lazily, on first access
    # to their interior points - reading block interiors here would trigger a
    # rebuild of every freestream block (tens of millions of points) and look
    # like a hang. Connector points were updated during the apply and cost
    # nothing to read. Block k-planes are interpolated between their edges,
    # so identical z(k) on every edge means identical stations everywhere.
    set ref "" ; set refName "" ; set worst 0.0 ; set nEdge 0
    foreach e $REG(fs,edges) {
        lassign $e con upperIsBegin
        set n [$con getDimension]
        set zs {}
        for {set q 1} {$q <= $n} {incr q} {
            set g [expr {$upperIsBegin ? $q : $n - $q + 1}]
            lappend zs [lindex [$con getXYZ -grid $g] 2]
        }
        incr nEdge
        if {$ref eq ""} { set ref $zs ; set refName [$con getName] ; continue }
        if {[llength $zs] != [llength $ref]} { set ok 0 ; glog "  [$con getName]: $n points, reference has [llength $ref]" ; continue }
        foreach a $zs c $ref {
            set d [expr {abs($a-$c)}]
            if {$d > $worst} { set worst $d }
        }
    }
    if {$worst > 1e-9} { set ok 0 }
    if {$ref ne "" && [llength $ref] > 1} {
        glog [format "  freestream edges: %d checked, max z(k) difference %.2e  %s" $nEdge $worst \
            [expr {$worst > 1e-9 ? "PROBLEM" : "ok"}]]
        glog [format "  freestream in mesh: plate spacing %.4f mm, top spacing %.4f mm" \
            [expr {([lindex $ref end-1]-[lindex $ref end])*1e3}] [expr {([lindex $ref 0]-[lindex $ref 1])*1e3}]]
    }
    foreach r {dif met} {
        if {[llength $REG($r,edges)] == 0} { continue }
        lassign [lindex $REG($r,edges) 0] con ub
        set n [$con getDimension]
        set g1 [vnorm [vsub [$con getXYZ -grid 2] [$con getXYZ -grid 1]]]
        set gn [vnorm [vsub [$con getXYZ -grid $n] [$con getXYZ -grid [expr {$n-1}]]]]
        set up [expr {$ub ? $g1 : $gn}] ; set lo [expr {$ub ? $gn : $g1}]
        glog [format "  %s in mesh (edge %s): %s %.4f mm, %s %.4f mm" $r [$con getName] \
            $::LBL($r,up) [expr {$up*1e3}] $::LBL($r,lo) [expr {$lo*1e3}]]
    }
    glog [expr {$ok ? "  OK - consistent k-dimensions and freestream stations" : "  PROBLEM - see above"}]
    meshTotals
}

proc doExport {} {
    global SPEC G
    set f [open $SPEC w]
    puts $f "# k-distribution spec for the MATLAB builder (metres, 0 = free)"
    puts $f "# region  N  type  upper_spacing  lower_spacing  growth_ratio (Capped only)"
    foreach {r label} {fs freestream dif diffuser met metering} {
        set type [expr {$G($r,uni) ? "Uniform" : $G($r,type)}]
        puts $f [format "%-10s %d %-9s %.6e %.6e %.5f" $label $G($r,N) $type [eff $r up] [eff $r lo] [ratioOf $r]]
    }
    close $f
    glog "wrote [file normalize $SPEC]"
}

# ===========================================================================
# GUI
# ===========================================================================

wm title . "K distribution - freestream / diffuser / metering"

proc regionFrame {r} {
    global LBL TYPES UI_SCALE
    set w .$r
    set len [expr {int(380*$UI_SCALE)}]
    labelframe $w -text $LBL($r,title) -padx 6 -pady 4

    label $w.nl -text "N"
    entry $w.n -textvariable ::G($r,N) -width 6
    label $w.tl -text "type"
    set m [tk_optionMenu $w.type ::G($r,type) {*}$TYPES]
    for {set i 0} {$i <= [$m index end]} {incr i} { $m entryconfigure $i -command refresh }
    checkbutton $w.uni -text "uniform" -variable ::G($r,uni) -command [list toggleUniform $r]
    label $w.ql -text "growth r"
    entry $w.q -textvariable ::G($r,ratio) -width 7
    grid $w.nl $w.n $w.tl $w.type $w.uni $w.ql $w.q -sticky w -padx 3
    bind $w.n <KeyRelease> refresh
    bind $w.q <KeyRelease> refresh

    foreach e {up lo} {
        label $w.${e}l -text "$LBL($r,$e) (mm)"
        checkbutton $w.${e}f -text "free" -variable ::G($r,${e}Free) -command refresh
        entry $w.${e}e -textvariable ::G($r,$e) -width 9
        scale $w.${e}s -variable ::G($r,${e}Log) -from $::LOGMIN -to 1 -resolution 0.005 \
            -orient horizontal -length $len -showvalue 0 -command [list fromSlider $r $e]
        bind $w.${e}e <KeyRelease> [list fromEntry $r $e]
        grid $w.${e}l $w.${e}f $w.${e}e $w.${e}s -sticky w -padx 3
        grid configure $w.${e}s -columnspan 2
    }
    label $w.out -font TkFixedFont -anchor w -justify left
    grid $w.out -columnspan 7 -sticky w
}

foreach r {fs dif met} { regionFrame $r }

frame .lk
checkbutton .lk.p -text "link plate spacing (diffuser = freestream)"  -variable linkPlate -command refresh
checkbutton .lk.j -text "link junction spacing (metering = diffuser)" -variable linkJunc  -command refresh
pack .lk.p .lk.j -side left -padx 6

frame .rg
label .rg.l1 -text "slider range:  min (mm)"
entry .rg.mn -textvariable SLMIN -width 9
label .rg.l2 -text "   max (x uniform spacing)"
entry .rg.mx -textvariable COARSE -width 6
pack .rg.l1 .rg.mn .rg.l2 .rg.mx -side left
bind .rg.mn <KeyRelease> refresh
bind .rg.mx <KeyRelease> refresh

label .kt   -font TkFixedFont -anchor w
label .tot  -font TkFixedFont -anchor w
label .hint -anchor w -text "Sliders are logarithmic. Tick 'free' to leave an end unconstrained. 'growth r' applies to the Capped type. Save before applying."

frame .bt
button .bt.s  -text "Scan"             -command doScan
button .bt.af -text "Apply freestream" -command doApplyFs
button .bt.ah -text "Apply hole"       -command doApplyHole
button .bt.ex -text "Export spec"      -command doExport
button .bt.v  -text "Verify"           -command doVerify
button .bt.c  -text "Close"            -command closeGui
pack .bt.s .bt.af .bt.ah .bt.ex .bt.v .bt.c -side left -padx 3

frame .pm
label .pm.l -text "plot:"
radiobutton .pm.s -text "spacing (log)"  -variable PLOTMODE -value spacing  -command drawPlot
radiobutton .pm.p -text "position (tanh shape)" -variable PLOTMODE -value position -command drawPlot
pack .pm.l .pm.s .pm.p -side left -padx 4
canvas .plot -width [expr {int(900*$UI_SCALE)}] -height [expr {int(230*$UI_SCALE)}] -background white
bind .plot <Configure> drawPlot
text .log -width 110 -height 12 -font TkFixedFont

pack .fs .dif .met -fill x -padx 8 -pady 3
pack .lk .rg .kt .tot .hint -fill x -padx 8
pack .bt -pady 6
pack .pm -anchor w -padx 8
pack .plot -fill x -padx 8 -pady 4
pack .log -fill both -expand 1 -padx 8 -pady 4

# clean shutdown: stop every callback before the window goes, or queued Tk
# events fire into the deleted Glyph interpreter
proc closeGui {} {
    set ::CLOSING 1
    catch {bind .plot <Configure> {}}
    foreach r {fs dif met} {
        catch {bind .$r.n <KeyRelease> {}}
        foreach e {up lo} {
            catch {.$r.${e}s configure -command {}}
            catch {bind .$r.${e}e <KeyRelease> {}}
        }
    }
    foreach id [after info] { catch {after cancel $id} }
    catch {update idletasks}
    destroy .
}
wm protocol . WM_DELETE_WINDOW closeGui
proc bgerror {msg} { if {$::CLOSING} { return } ; catch {glog "error: $msg"} }

glog "distribution types available in this build: $TYPES"
glog "Scanning..."
doScan
tkwait window .
