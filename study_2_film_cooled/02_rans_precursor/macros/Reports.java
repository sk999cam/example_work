// Reports.java -- setup doc step 10: field function eta, reports, monitors
// and monitor plots. Safe to play twice (reuses objects by name).
// Saves the sim in place.
//
//   mdot_coolant   mass flow on reservoir_inlet (target |3.664e-3| kg/s, BR = 1)
//   mdot_inlet, mdot_outlet   mass balance
//   mach_inlet     area-average Mach on inlet (~0.25)
//   eta_plate      area-average adiabatic effectiveness on plate_wall
//   yplus_max_plate, yplus_max_hole
//   time_per_iteration, time_total   wall-clock solver time (s)
//
// batch: starccm+ -batch macros/Reports.java <case>.sim

package macro;

import java.io.*;
import java.util.*;
import star.common.*;
import star.base.neo.*;
import star.base.report.*;
import star.flow.*;

public class Reports extends StarMacro {

  static final double T0_FS   = 300.0;     // K, freestream total temperature
  static final double T0_COOL = 199.02;    // K, coolant total temperature

  private Simulation sim;
  private BoundaryManager bm;

  public void execute() {
    execute0();
  }

  private void execute0() {
    sim = getActiveSimulation();
    bm = sim.getRegionManager().getRegion("fluid").getBoundaryManager();

    // ---- eta = (T0_fs - T) / (T0_fs - T0_cool), adiabatic effectiveness
    UserFieldFunction eta = (UserFieldFunction) sim.getFieldFunctionManager().hasObject("eta");
    if (eta == null) {
      eta = sim.getFieldFunctionManager().createFieldFunction();
      eta.setPresentationName("eta");
    }
    eta.setFunctionName("eta");
    eta.setDefinition("(" + T0_FS + " - $Temperature) / (" + T0_FS + " - " + T0_COOL + ")");

    List<Monitor> flow = new ArrayList<Monitor>();
    flow.add(report(MassFlowReport.class, "mdot_coolant", null, "reservoir_inlet"));
    flow.add(report(MassFlowReport.class, "mdot_inlet", null, "inlet"));
    flow.add(report(MassFlowReport.class, "mdot_outlet", null, "outlet"));

    List<Monitor> state = new ArrayList<Monitor>();
    state.add(report(AreaAverageReport.class, "mach_inlet", function("Mach Number"), "inlet"));
    state.add(report(AreaAverageReport.class, "eta_plate", eta, "plate_wall"));
    state.add(report(MaxReport.class, "yplus_max_plate", function("Wall Y+"), "plate_wall"));
    state.add(report(MaxReport.class, "yplus_max_hole", function("Wall Y+"), "hole_wall"));

    plot("Mass flow", flow);
    plot("Flow state", state);

    for (Object[] t : new Object[][] {
        {IteratorElapsedTimeReport.class, "time_per_iteration"},
        {CumulativeElapsedTimeReport.class, "time_total"}}) {
      String name = (String) t[1];
      if (sim.getReportManager().hasObject(name) == null) {
        @SuppressWarnings("unchecked")
        Report r = sim.getReportManager().createReport((Class<? extends Report>) t[0]);
        r.setPresentationName(name);
      }
    }

    sim.saveState(sim.getSessionDir() + File.separator
        + sim.getPresentationName() + ".sim");
  }

  // Create (or reuse) a report on one boundary, plus its monitor.
  private Monitor report(Class<? extends Report> cls, String name, FieldFunction ff,
      String boundary) {
    Report r = sim.getReportManager().hasObject(name);
    if (r == null) {
      r = sim.getReportManager().createReport(cls);
      r.setPresentationName(name);
    }
    if (ff != null) {
      ((ScalarReport) r).setFieldFunction(ff);
    }
    ((AnalysisReport) r).getParts().setObjects(bm.getBoundary(boundary));

    Monitor m = sim.getMonitorManager().hasObject(name + " Monitor");
    if (m == null) {
      m = r.createMonitor();
    }
    sim.println("report " + name + " on " + boundary + ", monitor " + m.getPresentationName());
    return m;
  }

  private void plot(String name, List<Monitor> monitors) {
    if (sim.getPlotManager().hasObject(name) == null) {
      sim.getPlotManager().createMonitorPlot(monitors, name);
    }
  }

  private FieldFunction function(String presentationName) {
    for (FieldFunction f : sim.getFieldFunctionManager().getObjects()) {
      if (f.getPresentationName().equals(presentationName)) {
        return f;
      }
    }
    throw new IllegalStateException("field function not found: " + presentationName);
  }
}
