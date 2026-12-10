// Regions.java -- read only: list every region, its boundaries (name, type, area) and interfaces, and the parts of
// each report (used to find why mass-flow reports read NaN after Gamma1.java's split). Prints "REGIONS" lines.
package macro;

import java.util.*;
import star.common.*;
import star.base.neo.*;
import star.base.report.*;

public class Regions extends StarMacro {
  Simulation sim;

  public void execute() {
    sim = getActiveSimulation();
    UserFieldFunction one = sim.getFieldFunctionManager().createFieldFunction();
    one.setDefinition("1.0");
    for (Region r : sim.getRegionManager().getRegions()) {
      say("region '" + r.getPresentationName() + "'");
      for (Boundary b : r.getBoundaryManager().getBoundaries()) {
        SurfaceIntegralReport a = sim.getReportManager().createReport(SurfaceIntegralReport.class);
        a.setFieldFunction(one);
        a.getParts().setObjects(b);
        say("  boundary '" + b.getPresentationName() + "' " + b.getBoundaryType().getPresentationName()
            + " area " + a.getReportMonitorValue());
        sim.getReportManager().deleteChildren(Arrays.asList((Report) a));
      }
    }
    for (Object o : sim.getInterfaceManager().getObjects()) {
      say("interface '" + ((NamedObject) o).getPresentationName() + "'");
    }
    for (Report r : sim.getReportManager().getObjects()) {
      if (r instanceof AnalysisReport) {
        StringBuilder s = new StringBuilder();
        for (NamedObject p : ((AnalysisReport) r).getParts().getObjects()) {
          String reg = p instanceof Boundary ? ((Boundary) p).getRegion().getPresentationName() + "/" : "";
          s.append(reg + p.getPresentationName() + "; ");
        }
        say("report '" + r.getPresentationName() + "' = " + r.getReportMonitorValue() + " parts: " + s);
      }
    }
  }

  void say(String s) {
    sim.println("REGIONS " + s);
  }
}
