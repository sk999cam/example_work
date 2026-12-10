package require PWI_Glyph 2

# ONE-CONNECTOR EXPERIMENT. Answers three questions in a single run:
#
#   Q1  Does setBeginSpacing mean the ACTUAL first cell, or the endpoint
#       DERIVATIVE of the stretching function?
#   Q2  Is DistributionTanh the Vinokur two-sided function?
#   Q3  Does re-distributing a connector that already bounds a domain
#       update the domain cleanly, or invalidate it?
#
# DECISION RULE for Q1/Q2 -- the script prints  delivered/requested:
#       ratio ~ 1.000  -> actual-cell convention (model is correct as is)
#       ratio ~ 1.037  -> derivative convention (model needs a correction)
#       neither        -> not Vinokur two-sided; model needs replacing
#
# *** THIS MODIFIES THE PROJECT. Do not save afterwards. ***
# It touches one free-class connector only (cut-x1-split-1). Undo with
# Ctrl+Z, or just close without saving.

set TARGET "cut-x1-split-1"
set CLUSTER 80.0                 ;# begin spacing = uniform / CLUSTER

if {[info script] ne ""} {
    set baseDir [file dirname [file dirname [file normalize [info script]]]]
} else {
    set baseDir [pwd]
}
set outFile [file join $baseDir artifacts test_spacing.txt]
set fp [open $outFile w]
proc emit {m} { global fp ; puts $fp $m ; puts $m }

proc cellsizes {con} {
    set n [$con getDimension]
    set p1 [$con getXYZ -grid 1]
    set p2 [$con getXYZ -grid 2]
    set pn [$con getXYZ -grid [expr {$n-1}]]
    set pN [$con getXYZ -grid $n]
    return [list [pwdist $p1 $p2] [pwdist $pn $pN]]
}
proc pwdist {a b} {
    set dx [expr {[lindex $b 0]-[lindex $a 0]}]
    set dy [expr {[lindex $b 1]-[lindex $a 1]}]
    set dz [expr {[lindex $b 2]-[lindex $a 2]}]
    return [expr {sqrt($dx*$dx+$dy*$dy+$dz*$dz)}]
}

set con [pw::GridEntity getByName $TARGET]
if {$con == ""} { emit "connector $TARGET not found" ; close $fp ; return }

set n   [$con getDimension]
set len [$con getLength -arc 1.0]
set uni [expr {$len/($n-1)}]
set sb  [expr {$uni/$CLUSTER}]
set se  $uni

emit "=== target ==="
emit [format "  %s   dim %d   length %.9e m   uniform cell %.9e m" $TARGET $n $len $uni]
emit [format "  request  begin %.9e m (%.4f um)   end %.9e m (%.4f um)" \
        $sb [expr {$sb*1e6}] $se [expr {$se*1e6}]]

set before [cellsizes $con]
emit [format "  before   first %.9e   last %.9e" [lindex $before 0] [lindex $before 1]]

# --- domains that use it, recorded BEFORE (Q3)
emit ""
emit "=== domains using $TARGET, before ==="
set owners {}
foreach d [pw::Grid getAll -type pw::Domain] {
    set ne [$d getEdgeCount]
    for {set e 1} {$e <= $ne} {incr e} {
        set edge [$d getEdge $e]
        for {set k 1} {$k <= [$edge getConnectorCount]} {incr k} {
            if {[[$edge getConnector $k] getName] eq $TARGET} {
                lappend owners $d
                emit [format "  %-8s dims %s   cells %d" \
                    [$d getName] [$d getDimensions] [$d getCellCount]]
                break
            }
        }
    }
}
set owners [lsort -unique $owners]

# --- apply. Try modifying the existing distribution first, which is what
#     Pointwise's own journals do; fall back to creating a fresh one.
emit ""
emit "=== apply ==="
set applied 0
if {![catch {
    set mode [pw::Application begin Modify [list $con]]
      set dist [$con getDistribution 1]
      $dist setBeginSpacing $sb
      $dist setEndSpacing   $se
    $mode end
} err]} {
    emit "  modify existing distribution: OK ($dist)"
    set applied 1
} else {
    emit "  modify existing distribution FAILED: $err"
    catch {$mode abort}
    if {![catch {
        set mode [pw::Application begin Modify [list $con]]
          set nd [pw::DistributionTanh create]
          $nd setBeginSpacing $sb
          $nd setEndSpacing   $se
          $con setDistribution 1 $nd
        $mode end
    } err2]} {
        emit "  create new DistributionTanh: OK"
        set applied 1
    } else {
        emit "  create new DistributionTanh FAILED: $err2"
        catch {$mode abort}
    }
}

if {!$applied} { emit "  nothing applied - stopping" ; close $fp ; return }

# --- measure
set after [cellsizes $con]
set af [lindex $after 0]
set al [lindex $after 1]
emit ""
emit "=== result ==="
emit [format "  dimension after      %d  (was %d)" [$con getDimension] $n]
emit [format "  delivered first cell %.9e m  (%.4f um)" $af [expr {$af*1e6}]]
emit [format "  delivered last  cell %.9e m  (%.4f um)" $al [expr {$al*1e6}]]
emit ""
emit [format "  >>> RATIO first delivered/requested = %.5f" [expr {$af/$sb}]]
emit [format "  >>> RATIO last  delivered/requested = %.5f" [expr {$al/$se}]]
emit ""
emit "      ~1.000 -> actual-cell convention, model correct"
emit "      ~1.037 -> derivative convention, model needs a correction"
emit "      neither -> DistributionTanh is not Vinokur two-sided"

# --- Q3: did the domains survive?
emit ""
emit "=== domains after (Q3: invalidation) ==="
foreach d $owners {
    set nm "?" ; set dims "?" ; set cc "?" ; set valid "?"
    catch {set nm [$d getName]}
    catch {set dims [$d getDimensions]}
    catch {set cc [$d getCellCount]}
    catch {set valid [$d isValid]}
    emit [format "  %-8s dims %-12s cells %-8s isValid %s" $nm $dims $cc $valid]
}
emit ""
emit "  If dims and cell counts are unchanged and isValid is 1, then"
emit "  re-dimensioning does NOT invalidate the domain and apply_dims.glf"
emit "  does not need a re-assembly pass."
emit ""
emit "*** PROJECT MODIFIED - do not save. Ctrl+Z or close without saving. ***"
close $fp
puts "wrote $outFile"
