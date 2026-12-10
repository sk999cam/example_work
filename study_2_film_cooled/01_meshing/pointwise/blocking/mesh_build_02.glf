# Fidelity Pointwise 2024.1 Journal file - Wed Sep 16 13:56:02 2026

package require PWI_Glyph 8.24.1

# CAD is read from the meshing directory (the parent of pointwise/), found
# from this script's own path so it does not matter where Pointwise was
# started from. Pasting into the Glyph console instead falls back to pwd.
if {[info script] ne ""} {
    set baseDir [file dirname [file dirname [file normalize [info script]]]]
} else {
    set baseDir [pwd]
}

pw::Application setUndoMaximumLevels 5
pw::Application reset
pw::Application markUndoLevel {Journal Reset}

pw::Application clearModified

pw::Display isolateLayer 0
set _TMP(mode_1) [pw::Application begin DatabaseImport]
  $_TMP(mode_1) initialize -strict -type Automatic [file join $baseDir geometry plate.step]
  $_TMP(mode_1) read
  $_TMP(mode_1) convert
$_TMP(mode_1) end
unset _TMP(mode_1)
pw::Application markUndoLevel {Import Database}

set _TMP(mode_1) [pw::Application begin DatabaseImport]
  $_TMP(mode_1) initialize -strict -type Automatic [file join $baseDir geometry hole_plug.step]
  $_TMP(mode_1) setAttribute FileModelSizeFromFile false
  $_TMP(mode_1) read
  $_TMP(mode_1) convert
$_TMP(mode_1) end
unset _TMP(mode_1)
pw::Application markUndoLevel {Import Database}

set _DB(1) [pw::DatabaseEntity getByName hole_plug]
set _TMP(mode_1) [pw::Application begin Modify [list $_DB(1)]]
  set _TMP(PW_1) [pw::Model assemble -reject _TMP(rejectEnts) -rejectReason _TMP(rejectReasons) -rejectLocation _TMP(rejectLocations) [list $_DB(1)]]
  unset _TMP(rejectEnts)
  unset _TMP(rejectReasons)
  unset _TMP(rejectLocations)
$_TMP(mode_1) end
unset _TMP(mode_1)
unset _TMP(PW_1)
pw::Application markUndoLevel {Assemble Models}

pw::Display zoomToFit -animate 1
set _TMP(PW_1) [pw::Collection create]
$_TMP(PW_1) set [list $_DB(1)]
$_TMP(PW_1) do setEnabled 0
$_TMP(PW_1) delete
unset _TMP(PW_1)
pw::Application markUndoLevel {Hide Entity}

set _DB(2) [pw::DatabaseEntity getByName {Part 5}]
set _TMP(PW_1) [pw::Collection create]
$_TMP(PW_1) set [list $_DB(2)]
$_TMP(PW_1) do setEnabled 0
$_TMP(PW_1) delete
unset _TMP(PW_1)
pw::Application markUndoLevel {Hide Entity}

set _DB(3) [pw::DatabaseEntity getByName quilt-14]
set _DB(4) [pw::DatabaseEntity getByName quilt-12]
pw::Display resetView -Z
pw::Display resetView -Z
set _TMP(PW_1) [pw::Connector createOnDatabase -parametricConnectors Aligned -merge 0 -reject _TMP(unused) [list $_DB(3)]]
unset _TMP(unused)
unset _TMP(PW_1)
pw::Application markUndoLevel {On DB Entities}

set _CN(1) [pw::GridEntity getByName con-5]
set _CN(2) [pw::GridEntity getByName con-4]
set _CN(3) [pw::GridEntity getByName con-12]
set _CN(4) [pw::GridEntity getByName con-6]
set _CN(5) [pw::GridEntity getByName con-7]
set _CN(6) [pw::GridEntity getByName con-11]
set _CN(7) [pw::GridEntity getByName con-9]
set _CN(8) [pw::GridEntity getByName con-2]
set _CN(9) [pw::GridEntity getByName con-3]
set _CN(10) [pw::GridEntity getByName con-1]
set _CN(11) [pw::GridEntity getByName con-8]
set _CN(12) [pw::GridEntity getByName con-10]
