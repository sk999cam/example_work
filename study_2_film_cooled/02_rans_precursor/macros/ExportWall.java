// ExportWall.java -- export the faces of a wall boundary, taken from EVERY region that has a boundary of that name
// (e.g. plate_wall after Gamma1.java split the fluid region), with the columns of PostProcess.java's wall_plate.csv:
// eta, Wall Shear Stress[i], Wall Y+, Temperature, Density, X, Y, Z (face values). Read only, never saves.
//
// batch: starccm+ -batch macros/ExportWall.java -jvmargs "-Dboundary=plate_wall -Dout=<file.csv>" <case>.sim

package macro;

import java.util.*;
import star.common.*;
import star.base.neo.*;
import star.base.report.*;

public class ExportWall extends StarMacro {

  public void execute() {
    Simulation sim = getActiveSimulation();
    String bn = System.getProperty("boundary", "plate_wall");
    String out = System.getProperty("out");
    List<NamedObject> parts = new ArrayList<>();
    for (Region r : sim.getRegionManager().getRegions()) {
      if (r.getBoundaryManager().has(bn)) {
        parts.add(r.getBoundaryManager().getBoundary(bn));
      }
    }
    sim.println("ExportWall: " + parts.size() + " boundaries named " + bn);
    XyzInternalTable t = sim.getTableManager().createTable(XyzInternalTable.class);
    t.getParts().setObjects(parts);
    List<FieldFunction> ff = new ArrayList<>();
    for (String n : new String[] {"eta", "WallShearStress", "WallYplus", "Temperature", "Density"}) {
      FieldFunction f = sim.getFieldFunctionManager().getFunction(n);
      ff.add(n.equals("WallShearStress") ? ((PrimitiveFieldFunction) f).getComponentFunction(0) : f);
    }
    t.setFieldFunctions(ff);
    t.setExtractVertexData(false);
    t.extract();
    t.export(out, ",");
    sim.println("ExportWall: wrote " + out);
  }
}
