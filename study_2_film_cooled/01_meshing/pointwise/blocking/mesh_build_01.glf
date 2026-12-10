# Fidelity Pointwise 2024.1 Journal file - Wed Sep 16 13:40:50 2026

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

pw::Connector setCalculateDimensionMethod Spacing
pw::Connector setCalculateDimensionMethod Explicit
pw::Database setModelSize 360
pw::Application markUndoLevel {Modify Tolerances}

set _TMP(mode_1) [pw::Application begin DatabaseImport]
  $_TMP(mode_1) initialize -strict -type Automatic [file join $baseDir geometry hole_plug.step]
  $_TMP(mode_1) setAttribute ImportLayerScheme SequentiallyFromLayer
  $_TMP(mode_1) setAttribute ImportLayerNumber 12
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
  pw::Display resetView -Z
$_TMP(mode_1) end
unset _TMP(mode_1)
unset _TMP(PW_1)
pw::Application markUndoLevel {Assemble Models}

set _TMP(mode_1) [pw::Application begin Modify [list $_DB(1)]]
  set _TMP(PW_1) [pw::Model assemble -reject _TMP(rejectEnts) -rejectReason _TMP(rejectReasons) -rejectLocation _TMP(rejectLocations) [list $_DB(1)]]
  unset _TMP(rejectEnts)
  unset _TMP(rejectReasons)
  unset _TMP(rejectLocations)
$_TMP(mode_1) end
unset _TMP(mode_1)
unset _TMP(PW_1)
pw::Application markUndoLevel {Assemble Models}

set _TMP(mode_1) [pw::Application begin DatabaseImport]
$_TMP(mode_1) abort
unset _TMP(mode_1)
