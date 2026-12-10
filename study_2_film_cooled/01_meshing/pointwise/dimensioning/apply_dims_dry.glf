package require PWI_Glyph 2

# DRY RUN wrapper. Reports what apply_dims.glf would change and changes
# nothing. Pointwise's File > Run Script cannot pass arguments, so the mode
# is set here and apply_dims.glf picks it up.

set APPLY_DIMS_DRY 1
set APPLY_DIMS_FORCE 0
source [file join [file dirname [file normalize [info script]]] apply_dims.glf]
