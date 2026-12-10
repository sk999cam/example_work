package require PWI_Glyph 2

# Orient the stacked hole blocks (diffuser on top, metering below) so that
#   K runs along the hole, increasing DOWNWARD: KMinimum at the top of
#     each block, KMaximum at the bottom. Matches 4DNS, where k counts from
#     the freestream down into the hole.
#   I and J come from the surface above:
#     - the top block (diffuser) inherits them from the footprint domain
#       lying on its top face
#     - each lower block inherits them from the block above it, at their
#       shared face, so I and J run straight through the junction
#
# All mappings are computed first, then applied, so DRY_RUN reports
# exactly what will be done.
#
# DRY_RUN 1            report only
# DRY_RUN 0            apply
# FORCE_RIGHT_HANDED 1 reverse J where the result would be left-handed

set DRY_RUN            0
set NAME_PATTERN       "*"
set FORCE_RIGHT_HANDED 0
set TOL                1e-7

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

set IDX {I J K}

proc bxyz {blk ijk} { return [$blk getXYZ -grid $ijk] }
proc setIdx {base d v} { lreplace $base $d $d $v }

# A proposed orientation is {iIdx iSgn jIdx jSgn kIdx kSgn}: new I runs
# along old index iIdx, forwards if iSgn is +1 and backwards if -1, etc.
# Convert a new-frame ijk to the old-frame ijk.
proc newToOld {dim map nijk} {
    lassign $map iIdx iSgn jIdx jSgn kIdx kSgn
    set old {0 0 0}
    foreach {idx sgn nv} [list $iIdx $iSgn [lindex $nijk 0] \
                               $jIdx $jSgn [lindex $nijk 1] \
                               $kIdx $kSgn [lindex $nijk 2]] {
        set n [lindex $dim $idx]
        set old [lreplace $old $idx $idx [expr {$sgn > 0 ? $nv : $n - $nv + 1}]]
    }
    return $old
}
proc newDims {dim map} {
    lassign $map iIdx iSgn jIdx jSgn kIdx kSgn
    list [lindex $dim $iIdx] [lindex $dim $jIdx] [lindex $dim $kIdx]
}

# ----------------------------------------------------------------------
# gather blocks and sort top-down
# ----------------------------------------------------------------------

set info {}
foreach blk [pw::Grid getAll -type pw::Block] {
    if {![string match $NAME_PATTERN [$blk getName]]} { continue }
    if {![$blk isOfType pw::BlockStructured]} { continue }
    set dim [$blk getDimensions]
    set mid {}
    foreach n $dim { lappend mid [expr {($n + 1) / 2}] }

    # along-hole index: largest end-face separation
    set h -1 ; set best -1.0
    for {set d 0} {$d < 3} {incr d} {
        set L [vnorm [vsub [bxyz $blk [setIdx $mid $d [lindex $dim $d]]] \
                           [bxyz $blk [setIdx $mid $d 1]]]]
        if {$L > $best} { set best $L ; set h $d }
    }
    set pLo [bxyz $blk [setIdx $mid $h 1]]
    set pHi [bxyz $blk [setIdx $mid $h [lindex $dim $h]]]
    set topAtMin [expr {[lindex $pLo 2] > [lindex $pHi 2]}]
    set topZ     [expr {$topAtMin ? [lindex $pLo 2] : [lindex $pHi 2]}]
    lappend info [list $topZ $blk $dim $h $topAtMin]
}
if {[llength $info] == 0} {
    puts "no structured blocks match '$NAME_PATTERN'"
    return
}
set info [lsort -real -decreasing -index 0 $info]

set doms [pw::Grid getAll -type pw::Domain]
set plan {}
set prev ""

foreach rec $info {
    lassign $rec topZ blk dim h topAtMin
    set nm [$blk getName]
    set topVal [expr {$topAtMin ? 1 : [lindex $dim $h]}]
    set kSgn   [expr {$topAtMin ? 1 : -1}]
    puts ""
    puts "=== $nm   dims $dim ==="
    puts "  along-hole index [lindex $IDX $h], top face at\
          [lindex $IDX $h][expr {$topAtMin ? {Minimum} : {Maximum}}]"

    set a [expr {($h + 1) % 3}]
    set c [expr {($h + 2) % 3}]
    if {$a > $c} { set t $a ; set a $c ; set c $t }
    set na [lindex $dim $a]
    set nc [lindex $dim $c]

    # --- reference corner and directions
    if {$prev eq ""} {
        # top block: from the domain on its top face
        set mid {}
        foreach n $dim { lappend mid [expr {($n + 1) / 2}] }
        set fcen [bxyz $blk [setIdx $mid $h $topVal]]
        set match ""
        foreach d $doms {
            if {![$d isOfType pw::DomainStructured]} { continue }
            set dd [$d getDimensions]
            if {!(([lindex $dd 0] == $na && [lindex $dd 1] == $nc) ||
                  ([lindex $dd 0] == $nc && [lindex $dd 1] == $na))} { continue }
            set dm [$d getXYZ -grid [list [expr {([lindex $dd 0]+1)/2}] \
                                          [expr {([lindex $dd 1]+1)/2}]]]
            if {[vnorm [vsub $dm $fcen]] < 1e-6} { set match $d ; break }
        }
        if {$match eq ""} {
            puts "  ERROR: no domain found on the top face of the top block"
            return
        }
        puts "  reference: domain [$match getName] on the top face"
        set r00 [$match getXYZ -grid {1 1}]
        set ri  [vunit [vsub [$match getXYZ -grid {2 1}] $r00]]
        set rj  [vunit [vsub [$match getXYZ -grid {1 2}] $r00]]
    } else {
        # lower block: from the bottom face of the block above, in that
        # block's proposed new frame
        lassign $prev pblk pdim pmap
        set pnd [newDims $pdim $pmap]
        set kb  [lindex $pnd 2]
        set r00 [bxyz $pblk [newToOld $pdim $pmap [list 1 1 $kb]]]
        set ri  [vunit [vsub [bxyz $pblk [newToOld $pdim $pmap [list 2 1 $kb]]] $r00]]
        set rj  [vunit [vsub [bxyz $pblk [newToOld $pdim $pmap [list 1 2 $kb]]] $r00]]
        puts "  reference: bottom face of [$pblk getName]"
    }

    # --- block top-face corner at the reference (1,1)
    set corner ""
    foreach va [list 1 $na] {
        foreach vc [list 1 $nc] {
            set ijk [setIdx [setIdx [setIdx {1 1 1} $h $topVal] $a $va] $c $vc]
            if {[vnorm [vsub [bxyz $blk $ijk] $r00]] < $TOL} { set corner $ijk }
        }
    }
    if {$corner eq ""} {
        puts "  ERROR: reference corner does not coincide with a corner of this block's top face"
        puts "         (the blocks may not share the junction face exactly)"
        return
    }

    # directions one step inward along a and c
    set dirs {}
    foreach d [list $a $c] {
        set v [lindex $corner $d]
        set s [expr {$v == 1 ? 1 : -1}]
        set e [vunit [vsub [bxyz $blk [setIdx $corner $d [expr {$v + $s}]]] \
                           [bxyz $blk $corner]]]
        lappend dirs [list $d $s $e]
    }
    lassign [lindex $dirs 0] da sa ea
    lassign [lindex $dirs 1] dc sc ec

    if {abs([vdot $ea $ri]) >= abs([vdot $ec $ri])} {
        set iIdx $da ; set iSgn $sa ; set iVec $ea
        set jIdx $dc ; set jSgn $sc ; set jVec $ec
    } else {
        set iIdx $dc ; set iSgn $sc ; set iVec $ec
        set jIdx $da ; set jSgn $sa ; set jVec $ea
    }
    if {[vdot $iVec $ri] < 0} { puts "  WARNING: I direction disagrees with the reference" }
    if {[vdot $jVec $rj] < 0} { puts "  WARNING: J direction disagrees with the reference" }

    # Handedness is measured at the centre of the top face, not at the
    # reference corner: the corners sit on smooth boundaries (fillet
    # tangencies, circle H-corners) where the I and J edges are nearly
    # collinear, so I x J there is ~0 and its sign is noise.
    set cm {}
    foreach n $dim { lappend cm [expr {($n + 1) / 2}] }
    set cm [setIdx $cm $h $topVal]
    set p0 [bxyz $blk $cm]
    set iVecC [vunit [vsub [bxyz $blk [setIdx $cm $iIdx [expr {[lindex $cm $iIdx] + $iSgn}]]] $p0]]
    set jVecC [vunit [vsub [bxyz $blk [setIdx $cm $jIdx [expr {[lindex $cm $jIdx] + $jSgn}]]] $p0]]
    set kVecC [vunit [vsub [bxyz $blk [setIdx $cm $h [expr {$topVal + $kSgn}]]] $p0]]
    set triple [vdot [vcross $iVecC $jVecC] $kVecC]
    set rh [expr {$triple > 0}]
    puts "  handedness at face centre: [expr {$rh ? {right} : {LEFT}}]  (triple [format %.3f $triple])"
    if {!$rh && $FORCE_RIGHT_HANDED} {
        set jSgn [expr {-$jSgn}]
        puts "  reversing J to make it right-handed"
    }

    set map [list $iIdx $iSgn $jIdx $jSgn $h $kSgn]
    set fI "[lindex $IDX $iIdx][expr {$iSgn > 0 ? {Minimum} : {Maximum}}]"
    set fJ "[lindex $IDX $jIdx][expr {$jSgn > 0 ? {Minimum} : {Maximum}}]"
    set fK "[lindex $IDX $h][expr {$kSgn > 0 ? {Minimum} : {Maximum}}]"
    puts "  new IMinimum <- old $fI"
    puts "  new JMinimum <- old $fJ"
    puts "  new KMinimum <- old $fK"
    puts "  new dims [newDims $dim $map]"

    lappend plan [list $blk $fI $fJ $fK]
    set prev [list $blk $dim $map]
}

if {$DRY_RUN} {
    puts ""
    puts "dry run - nothing changed. Set DRY_RUN 0 to apply."
    return
}

# ----------------------------------------------------------------------
# apply
# ----------------------------------------------------------------------

puts ""
foreach p $plan {
    lassign $p blk fI fJ fK
    if {$fI eq "IMinimum" && $fJ eq "JMinimum" && $fK eq "KMinimum"} {
        puts "  [$blk getName]: already oriented"
        continue
    }
    set done 0
    foreach form [list [list $fI $fJ $fK] [list [list $fI $fJ $fK]]] {
        if {![catch {eval [linsert $form 0 $blk setOrientation]} err]} {
            set done 1
            puts "  [$blk getName]: oriented, dims now [$blk getDimensions]"
            break
        }
    }
    if {!$done} {
        puts "  [$blk getName]: setOrientation rejected: $err"
        catch {$blk setOrientation} usage
        puts "  usage reported by Pointwise: $usage"
        puts "  STOPPING - paste this output so the call can be corrected"
        return
    }
}
puts "done"
