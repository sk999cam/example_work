// FSTProbes.java -- freestream turbulence-intensity probes, with monitors.
// Field function TI = sqrt(2/3 k) / |U|. Point probes at mid-pitch (y = S/2),
// z = 4D (above the boundary layer and the jet), x/D = -14, -10, -5, 0, 5.
// Each is a Maximum report on its point, with a monitor, in the plot
// "Freestream TI". Saves the sim in place.
//
// batch: starccm+ -batch macros/FSTProbes.java <case>.sim

package macro;

import java.io.File;
import java.util.*;
import star.common.*;
import star.base.neo.*;
import star.base.report.*;
import star.vis.*;

public class FSTProbes extends StarMacro {

  static final double D = 0.00775, S = 6 * D;
  static final double[] XD = {-14, -10, -5, 0, 5};

  public void execute() {
    Simulation sim = getActiveSimulation();
    Region fluid = sim.getRegionManager().getRegion("fluid");

    UserFieldFunction ti = null;
    for (FieldFunction f : sim.getFieldFunctionManager().getObjects()) {
      if (f instanceof UserFieldFunction && f.getPresentationName().equals("TI")) {
        ti = (UserFieldFunction) f;
      }
    }
    if (ti == null) {
      ti = sim.getFieldFunctionManager().createFieldFunction();
      ti.setPresentationName("TI");
      ti.setFunctionName("TI");
    }
    ti.setDefinition("sqrt(2.0/3.0*${TurbulentKineticEnergy}) / max(mag($${Velocity}), 1e-6)");

    List<Monitor> mons = new ArrayList<Monitor>();
    for (double xd : XD) {
      String name = String.format("TI_fs_xD%+.0f", xd);
      PointPart p = (PointPart) sim.getPartManager().hasObject("pt_" + name);
      if (p == null) {
        p = sim.getPartManager().createPointPart();
        p.setPresentationName("pt_" + name);
      }
      p.getInputParts().setObjects(fluid);
      p.getPointCoordinate().setInternalVector(new DoubleVector(new double[] {xd * D, 0.5 * S, 4 * D}));
      MaxReport r = (MaxReport) sim.getReportManager().hasObject(name);
      if (r == null) {
        r = sim.getReportManager().createReport(MaxReport.class);
        r.setPresentationName(name);
      }
      r.setFieldFunction(ti);
      r.getParts().setObjects(p);
      Monitor m = sim.getMonitorManager().hasObject(name + " Monitor");
      if (m == null) {
        m = r.createMonitor();
      }
      mons.add(m);
      sim.println(String.format("FST %s at x/D %+.0f, z/D 4: TI = %.4f", name, xd,
          r.getReportMonitorValue()));
    }
    if (sim.getPlotManager().hasObject("Freestream TI") == null) {
      sim.getPlotManager().createMonitorPlot(mons, "Freestream TI");
    }
    sim.saveState(sim.getSessionDir() + File.separator + sim.getPresentationName() + ".sim");
  }
}
