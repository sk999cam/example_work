package require PWI_Glyph 2

# FORCE wrapper. Applies even to connectors that still carry break
# points. Only use this if you have decided the break points are safe. Pointwise's File > Run Script cannot pass arguments, so the mode
# is set here and apply_dims.glf picks it up.

set APPLY_DIMS_DRY 0
set APPLY_DIMS_FORCE 1
source [file join [file dirname [file normalize [info script]]] apply_dims.glf]
