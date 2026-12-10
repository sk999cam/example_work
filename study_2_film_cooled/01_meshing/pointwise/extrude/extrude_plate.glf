package require PWI_Glyph 2

# Extrude every plate-plane domain into its OWN block, all in one run,
# along a shared path connector.
#
# Why not the Extrude panel: given several adjacent domains, it combines
# those that tile a rectangle into one block face, so it builds fewer,
# larger blocks. That breaks the one-to-one pairing between the column
# blocks over the hole and the hole blocks below, and moves block
# boundaries you placed deliberately.
#
# Here each domain gets its own block first, then all blocks are extruded
# together in a single solver run. Running them together is what makes
# neighbouring blocks share their side faces rather than duplicate them.
#
# The path connector carries the k-distribution: dimension and distribute
# it as you want the column (first spacing at the plate end). Every block
# gets exactly the same k-stations.
#
# DRY_RUN 1  list the domains and path, create nothing
# DRY_RUN 0  create and extrude

set DRY_RUN  0
set PATH_CON "kpath"     ;# name of the vertical path connector
set ZTOL     1e-7
set PREFIX   "col-"

# ----------------------------------------------------------------------

set path [pw::GridEntity getByName $PATH_CON]
if {$path eq ""} {
    puts "ERROR: path connector '$PATH_CON' not found - create it and set PATH_CON"
    return
}
set nk [$path getDimension]
set pa [$path getXYZ -grid 1]
set pb [$path getXYZ -grid $nk]
puts "path '$PATH_CON': $nk points, from $pa to $pb"
if {$nk < 2} {
    puts "ERROR: dimension the path connector first"
    return
}
if {[lindex $pa 2] > [lindex $pb 2]} {
    puts "WARNING: the path runs downward - it should start at the plate and go up"
}

# plate-plane structured domains
set doms {}
foreach d [pw::Grid getAll -type pw::Domain] {
    if {![$d isOfType pw::DomainStructured]} { continue }
    lassign [$d getDimensions] ni nj
    set flat 1
    foreach i [list 1 [expr {($ni+1)/2}] $ni] {
        foreach j [list 1 [expr {($nj+1)/2}] $nj] {
            if {abs([lindex [$d getXYZ -grid [list $i $j]] 2]) > $ZTOL} {
                set flat 0 ; break
            }
        }
        if {!$flat} { break }
    }
    if {$flat} { lappend doms $d }
}
puts "plate-plane domains: [llength $doms]"
foreach d $doms {
    puts [format "  %-12s %s" [$d getName] [$d getDimensions]]
}

if {$DRY_RUN} {
    puts ""
    puts "dry run - nothing created. Check the domain list, then set DRY_RUN 0."
    puts "It should be the plate-plane domains plus the five hole footprint faces,"
    puts "and must NOT include the old single footprint domain."
    return
}

# ----------------------------------------------------------------------
# one block per domain
# ----------------------------------------------------------------------

set blks {}
set mode [pw::Application begin Create]
foreach d $doms {
    set blk [pw::BlockStructured create]
    $blk addFace [pw::FaceStructured createFromDomains $d]
    $blk setName "$PREFIX[$d getName]"
    lappend blks $blk
}
$mode end
puts "created [llength $blks] blocks, one per domain"

# ----------------------------------------------------------------------
# extrude all of them together along the path
# ----------------------------------------------------------------------

if {[catch {pw::Application begin ExtrusionSolver $blks} solver]} {
    puts "ERROR: could not start the extrusion solver: $solver"
    return
}

set ok 1
foreach blk $blks {
    foreach {attr val} [list Mode Path \
                             PathConnectors [list $path] \
                             PathUseTangent 1] {
        if {[catch {$blk setExtrusionSolverAttribute $attr $val} err]} {
            puts "  setExtrusionSolverAttribute $attr rejected on [$blk getName]: $err"
            set ok 0
            break
        }
    }
    if {!$ok} { break }
}
if {!$ok} {
    $solver abort
    puts "STOPPING - paste this output so the attribute calls can be corrected"
    return
}

if {[catch {$solver run [expr {$nk - 1}]} err]} {
    puts "extrusion run failed: $err"
    $solver abort
    return
}
$solver end

puts ""
foreach blk $blks {
    puts [format "  %-18s dims %s" [$blk getName] [$blk getDimensions]]
}
puts "done - [llength $blks] column blocks, K = 1 at the plate"
puts "next: reverse K on all of them, so KMinimum is at the freestream top"
