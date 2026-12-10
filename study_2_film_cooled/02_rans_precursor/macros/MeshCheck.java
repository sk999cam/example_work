// MeshCheck.java -- setup doc step 6: mesh diagnostics without the GUI dialog.
//
// - previewInvalidCells with STAR's default removal thresholds (counts only,
//   removes nothing)
// - min/max reports of Skewness Angle, Cell Quality, Volume Change and
//   Face Validity over region "fluid" (kept as reports mesh_min_* / mesh_max_*)
// Writes starccm/<sim name>/mesh_check.txt. Does not save the sim.
//
// batch: starccm+ -batch macros/MeshCheck.java <case>.sim

package macro;

import java.io.*;
import java.util.*;
import star.common.*;
import star.base.neo.*;
import star.base.report.*;

public class MeshCheck extends StarMacro {

  static final String[] FUNCTIONS = {
    "Skewness Angle", "Cell Quality", "Volume Change", "Face Validity"};

  public void execute() {
    execute0();
  }

  private void execute0() {
    Simulation sim = getActiveSimulation();
    Region region = sim.getRegionManager().getRegion("fluid");
    List<Region> regions = new ArrayList<Region>(Arrays.asList(region));
    MeshManager mm = sim.getMeshManager();
    StringBuilder out = new StringBuilder();

    // face validity 0.51, cell quality 1e-8, volume change 1e-10,
    // 1 contiguous cell, min face area 0, min cell volume 0
    NeoProperty invalid = mm.previewInvalidCells(regions, 0.51, 1.0e-8, 1.0e-10, 1, 0.0, 0.0);
    out.append("invalid cells (STAR default thresholds): " + invalid + "\n\n");

    for (String name : FUNCTIONS) {
      FieldFunction ff = null;
      for (FieldFunction f : sim.getFieldFunctionManager().getObjects()) {
        if (f.getPresentationName().equals(name)) {
          ff = f;
        }
      }
      if (ff == null) {
        out.append(name + ": field function not found\n");
        continue;
      }
      double lo = extreme(sim, MinReport.class, "mesh_min_", name, ff, region);
      double hi = extreme(sim, MaxReport.class, "mesh_max_", name, ff, region);
      out.append(String.format("%-15s min %-12.6g max %-12.6g%n", name, lo, hi));
    }

    sim.println(out.toString());
    File file = new File(new File(resolvePath(".."), sim.getPresentationName()), "mesh_check.txt");
    try (PrintWriter pw = new PrintWriter(new FileWriter(file))) {
      pw.print(out.toString());
      sim.println("Wrote " + file.getPath());
    } catch (IOException e) {
      sim.println("Could not write " + file.getPath() + ": " + e);
    }
  }

  private <T extends Report> double extreme(Simulation sim, Class<T> cls, String prefix,
      String name, FieldFunction ff, Region region) {
    String rname = prefix + name.replace(' ', '_');
    ScalarReport r = (ScalarReport) sim.getReportManager().hasObject(rname);
    if (r == null) {
      r = (ScalarReport) sim.getReportManager().createReport(cls);
      r.setPresentationName(rname);
    }
    r.setFieldFunction(ff);
    r.getParts().setObjects(region);
    return r.getReportMonitorValue();
  }
}
