package require PWI_Glyph 2

# Apply the dimensioning from dims_out.tcl (plan section 5).
#
# Reads dims_out.tcl, not dims_out.json: Glyph has no JSON parser and a
# hand-rolled one is a liability in a script that mutates the project.
# export_dims.py writes both from the same dict so they cannot drift.
#
# Verified by test_spacing.glf on 2024.1:
#   - setBeginSpacing/setEndSpacing set the ACTUAL first/last cell size;
#     delivered/requested came back 1.00000 on both ends
#   - re-distributing a connector that bounds a domain does NOT invalidate
#     it (dims, cell count and isValid all unchanged), so no re-assembly
#
# BREAK POINTS: three connectors carry them (con-5-split-1, con-5-split-3,
# con-5-split-5). Points split across hidden subconnectors are what caused
# the earlier fan-shaped distribution, so this script REFUSES to touch a
# connector with more than one subconnector unless -force is passed.
# Clear them first: Grid > Distribute > Break Points > Delete All, and
# untick "Keep Break Points" in Defaults.
#
# *** MODIFIES THE PROJECT. Save a copy first. ***
#
# Usage, in the GUI (File > Run Script):
#         apply_dims_dry.glf        report what would change, change nothing
#         apply_dims.glf            apply
#         apply_dims_force.glf      apply even to connectors with break points
#
# Usage, in batch:
#         pointwise -b apply_dims.glf -dry

# Pointwise's File > Run Script passes no arguments and does not even
# define argv, so read the mode from globals first and fall back to argv
# only when it exists (batch use via  pointwise -b).
if {![info exists APPLY_DIMS_DRY]}   { set APPLY_DIMS_DRY 0 }
if {![info exists APPLY_DIMS_FORCE]} { set APPLY_DIMS_FORCE 0 }
set DRY   $APPLY_DIMS_DRY
set FORCE $APPLY_DIMS_FORCE
if {[info exists argv]} {
    foreach a $argv {
        if {$a eq "-dry"}   { set DRY 1 }
        if {$a eq "-force"} { set FORCE 1 }
    }
}
# reset so a later run in the same session does not inherit this one
set APPLY_DIMS_DRY 0
set APPLY_DIMS_FORCE 0

if {[info script] ne ""} {
    set baseDir [file dirname [file dirname [file normalize [info script]]]]
} else {
    set baseDir [pwd]
}
set inFile  [file join $baseDir artifacts dims_out.tcl]
set outFile [file join $baseDir artifacts apply_dims.txt]

if {![file exists $inFile]} {
    puts "missing $inFile - run python/export_dims.py first"
    return
}

set fp [open $outFile w]
proc emit {m} { global fp ; puts $fp $m ; puts $m }

source $inFile
emit "=== apply_dims [expr {$DRY ? {(DRY RUN)} : {}}] ==="
emit "  source  $inFile"
emit "  entries [llength $DIMS_OUT]"
emit ""

proc pwdist {a b} {
    set dx [expr {[lindex $b 0]-[lindex $a 0]}]
    set dy [expr {[lindex $b 1]-[lindex $a 1]}]
    set dz [expr {[lindex $b 2]-[lindex $a 2]}]
    return [expr {sqrt($dx*$dx+$dy*$dy+$dz*$dz)}]
}
proc firstlast {con} {
    set n [$con getDimension]
    if {$n < 2} { return [list 0.0 0.0] }
    return [list \
        [pwdist [$con getXYZ -grid 1] [$con getXYZ -grid 2]] \
        [pwdist [$con getXYZ -grid [expr {$n-1}]] [$con getXYZ -grid $n]]]
}

set nOK 0 ; set nSkip 0 ; set nFail 0
set skipped {}

foreach rec $DIMS_OUT {
    lassign $rec name dim dist sb se cid locked

    set con [pw::GridEntity getByName $name]
    if {$con == ""} {
        emit [format "  %-24s MISSING - skipped" $name]
        incr nFail ; continue
    }

    set nsub 1
    catch {set nsub [$con getSubConnectorCount]}
    if {$nsub > 1 && !$FORCE} {
        emit [format "  %-24s SKIPPED - %d subconnectors (break points)" $name $nsub]
        lappend skipped $name
        incr nSkip ; continue
    }

    set before [firstlast $con]
    set curdim [$con getDimension]

    if {$DRY} {
        emit [format "  %-24s dim %4d->%4d  begin %.4e->%.4e  end %.4e->%.4e" \
            $name $curdim $dim [lindex $before 0] $sb [lindex $before 1] $se]
        incr nOK ; continue
    }

    if {[catch {
        set mode [pw::Application begin Modify [list $con]]
          if {$curdim != $dim} { $con setDimension $dim }
          set d [$con getDistribution 1]
          # Replace the distribution only if it is not already the right type
          if {![string match "*DistributionTanh*" $d]} {
              set d [pw::DistributionTanh create]
              $con setDistribution 1 $d
          }
          $d setBeginSpacing $sb
          $d setEndSpacing   $se
        $mode end
    } err]} {
        catch {$mode abort}
        emit [format "  %-24s FAILED: %s" $name $err]
        incr nFail ; continue
    }

    set after [firstlast $con]
    set eb [expr {$sb > 0 ? [lindex $after 0]/$sb : 0}]
    set ee [expr {$se > 0 ? [lindex $after 1]/$se : 0}]
    set flag ""
    if {abs($eb-1.0) > 0.02 || abs($ee-1.0) > 0.02} { set flag "   <-- CHECK" }
    emit [format "  %-24s dim %4d  delivered/requested  begin %.5f  end %.5f%s" \
        $name [$con getDimension] $eb $ee $flag]
    incr nOK
}

emit ""
emit "=== summary ==="
emit "  applied $nOK   skipped $nSkip   failed $nFail"
if {[llength $skipped]} {
    emit ""
    emit "  skipped for break points:"
    foreach s $skipped { emit "    $s" }
    emit "  Clear them (Grid > Distribute > Break Points > Delete All), untick"
    emit "  'Keep Break Points' in Defaults, then re-run."
}

# Domains should survive untouched - test_spacing.glf established this, but
# re-check across the whole apply rather than assume it generalises.
emit ""
emit "=== domain check ==="
set bad 0
foreach d [pw::Grid getAll -type pw::Domain] {
    set v 1
    catch {set v [$d isValid]}
    if {!$v} { incr bad ; emit [format "  %-8s INVALID" [$d getName]] }
}
if {$bad == 0} {
    emit "  all [llength [pw::Grid getAll -type pw::Domain]] domains valid"
} else {
    emit "  $bad invalid - re-assembly needed"
}

close $fp
puts ""
puts "wrote $outFile"
if {!$DRY} { puts "run examine_domains.glf next" }
