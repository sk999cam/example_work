package require PWI_Glyph 2

# Diagnostic: find out why dump_curves.glf wrote an empty file.
# Run this the same way you ran dump_curves.glf.
# Output appears in the Messages window.

puts "=== all connectors in the project ==="
set cons [pw::Grid getAll -type pw::Connector]
puts "count: [llength $cons]"
foreach con $cons {
    puts "  name=[$con getName]   dim=[$con getDimension]"
}

puts "=== probe the first connector ==="
if {[llength $cons] > 0} {
    set c [lindex $cons 0]
    puts "handle: $c"

    if {[catch {$c getLength -arc 1.0} res]} {
        puts "getLength -arc  FAILED: $res"
    } else {
        puts "getLength -arc 1.0 = $res"
    }

    if {[catch {$c getPosition -arc 0.5} res]} {
        puts "getPosition -arc  FAILED: $res"
    } else {
        puts "getPosition -arc 0.5 = $res"
    }

    if {[catch {$c getXYZ -arc 0.5} res]} {
        puts "getXYZ -arc  FAILED: $res"
    } else {
        puts "getXYZ -arc 0.5 = $res"
    }
} else {
    puts "no connectors found"
}

puts "=== test getByName ==="
foreach nm {con-1 con-5-split-1 con-5-split-2} {
    if {[catch {pw::GridEntity getByName $nm} res]} {
        puts "pw::GridEntity getByName $nm  FAILED: $res"
    } else {
        puts "pw::GridEntity getByName $nm  -> '$res'"
    }
}

puts "=== test write permission ==="
if {[info script] ne ""} {
    set baseDir [file dirname [file dirname [file normalize [info script]]]]
} else {
    set baseDir [pwd]
}
set testPath [file join $baseDir artifacts glyph_write_test.txt]
if {[catch {
    set fp [open $testPath w]
    puts $fp "hello"
    close $fp
} res]} {
    puts "write FAILED: $res"
} else {
    puts "wrote $testPath OK"
}
