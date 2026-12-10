// Unsteady.java -- switch a converged RANS sim to URANS (docs/urans_plan.md).
//
//  - continuum: Steady -> Implicit Unsteady; physics models and BCs unchanged
//  - Δt (-Ddt, default 2e-6 s), 2nd-order time
//  - coupled implicit: constant CFL (-Dcfl, default 50, STAR's unsteady default;
//    the RANS sims use the steady-only Automatic control)
//  - stopping: Maximum Inner Iterations (-DinnerIters, default 10), Maximum
//    Physical Time (-DtMax, default 28.8 ms = 8 flow-throughs), Stop File on,
//    Maximum Steps off
//  - field mean monitors from -DavgStart (default 10.8 ms = 3 flow-throughs,
//    i.e. time step avgStart/dt = 5400), every time step, on the fluid region
//    and plate_wall: u, v, w, T, p, eta, k, omega, rho, viscosity ratio,
//    intermittency, plate wall shear x; and means of the products uu vv ww uv
//    uw vw TT uT vT wT (Reynolds stresses, resolved k, turbulent heat flux)
//  - time series: wall-normal lines (z = 0..3D) at x/D -10 -5 -3 -2 3 5 7 10
//    15 20 on the centreline and mid-pitch, streamwise lines (x/D -10..24) on
//    the centreline at z 0.5D/1D and mid-pitch at z 0.1D/0.5D; table
//    "ts_lines" (u v w T p k omega) auto-written to -DtsDir (default
//    "timeseries") as ts_<n>.csv every -DtsEvery (default 2) time steps from
//    the averaging start
//  - point probes probe_xD<n> (y = 0, z = 0.5D) at x/D 1, 3, 5, 10, 20 with
//    u, w and T reports and monitors, plot "Probes"
//  - every report monitor sampled once per time step (not per inner iteration)
//  - checks the continuum is SST k-omega + gamma-Re_theta (stops otherwise)
//  - -DtsEvery=0: no lines and no x/D probes (the DNS point sets come from DnsOutputs.java)
// Physical time starts at 0 here. Read-back to starccm/<sim name>/unsteady.txt.
// Saves the sim in place.
//
// batch: starccm+ -batch macros/Unsteady.java <case>.sim

package macro;

import java.io.*;
import java.util.*;
import star.common.*;
import star.base.neo.*;
import star.base.report.*;
import star.coupledflow.*;
import star.vis.*;
import star.turbulence.*;
import star.kwturb.*;

public class Unsteady extends StarMacro {

  static final double D = 0.00775;                       // m, metering hole
  static final double[] PROBE_XD = {1, 3, 5, 10, 20};
  static final double[] TS_XD = {-10, -5, -3, -2, 3, 5, 7, 10, 15, 20};

  private Simulation sim;
  private final StringBuilder log = new StringBuilder();

  public void execute() {
    execute0();
  }

  private void execute0() {
    sim = getActiveSimulation();
    double dt = dbl("dt", 2.0e-6);
    double cfl = dbl("cfl", 50.0);
    int inner = Integer.parseInt(System.getProperty("innerIters", "10"));
    double tMax = dbl("tMax", 0.0288);
    double avgStart = dbl("avgStart", 0.0108);
    int tsEvery = Integer.parseInt(System.getProperty("tsEvery", "2"));
    String tsDir = System.getProperty("tsDir", "timeseries");
    Region fluid = sim.getRegionManager().getRegion("fluid");
    Boundary plate = fluid.getBoundaryManager().getBoundary("plate_wall");

    // ---- physics: must be k-omega SST with the gamma-Re_theta transition model
    PhysicsContinuum pc = (PhysicsContinuum) sim.getContinuumManager().getContinuum("Physics 1");
    boolean sst = pc.getModelManager().hasModel(SstKwTurbModel.class) != null;
    boolean grt = pc.getModelManager().hasModel(GammaReThetaTransitionModel.class) != null;
    log.append("turbulence: SST k-omega " + sst + ", gamma-Re_theta transition " + grt + "\n");
    if (!sst || !grt) {
      throw new IllegalStateException("the continuum is not SST k-omega + gamma-Re_theta");
    }

    // ---- time model
    Model steady = pc.getModelManager().hasModel(SteadyModel.class);
    if (steady != null) {
      pc.disableModel(steady);
    }
    pc.enable(ImplicitUnsteadyModel.class);

    ImplicitUnsteadySolver ius = (ImplicitUnsteadySolver)
        sim.getSolverManager().getSolver(ImplicitUnsteadySolver.class);
    ius.setTimeStep(dt);
    ius.getTimeDiscretizationOption().setSelected(TimeDiscretizationOption.Type.SECOND_ORDER);
    log.append("time step " + ius.getTimeStep().getInternalValue() + " s, "
        + ius.getTimeDiscretizationOption().getSelectedElement() + "\n");

    CoupledImplicitSolver cis = (CoupledImplicitSolver)
        sim.getSolverManager().getSolver(CoupledImplicitSolver.class);
    constantCfl(cis);
    cis.setCFL(cfl);
    log.append("coupled implicit: courant option " + cis.getSelectedCourantOption()
        + ", CFL " + cis.getCFL() + "\n");

    // ---- stopping criteria
    for (SolverStoppingCriterion c : sim.getSolverStoppingCriterionManager().getObjects()) {
      if (c instanceof StepStoppingCriterion) {
        c.setIsUsed(false);
      } else if (c instanceof InnerIterationStoppingCriterion) {
        ((InnerIterationStoppingCriterion) c).setMaximumNumberInnerIterations(inner);
        c.setIsUsed(true);
      } else if (c instanceof PhysicalTimeStoppingCriterion) {
        ((PhysicalTimeStoppingCriterion) c).setMaximumTime(tMax);
        c.setIsUsed(true);
      } else if (c instanceof AbortFileStoppingCriterion) {
        c.setIsUsed(true);
      }
    }
    log.append("stopping criteria:\n");
    for (SolverStoppingCriterion c : sim.getSolverStoppingCriterionManager().getObjects()) {
      String v = "";
      if (c instanceof InnerIterationStoppingCriterion) {
        v = " " + ((InnerIterationStoppingCriterion) c).getMaximumNumberInnerIterations();
      } else if (c instanceof PhysicalTimeStoppingCriterion) {
        v = " " + ((PhysicalTimeStoppingCriterion) c).getMaximumTime().getInternalValue() + " s";
      } else if (c instanceof StepStoppingCriterion) {
        v = " " + ((StepStoppingCriterion) c).getMaximumNumberSteps();
      }
      log.append(String.format("  %-28s used %-5s%s%n", c.getPresentationName(), c.getIsUsed(), v));
    }

    // ---- report monitors: once per time step
    for (Monitor m : sim.getMonitorManager().getMonitors()) {
      if (m instanceof ReportMonitor) {
        m.getStarUpdate().getUpdateModeOption().setSelected(StarUpdateModeOption.Type.TIMESTEP);
      }
    }

    // ---- time-averaged fields (first moments, and second moments as means of
    //      products: <u'v'> = mean_uv - mean_u mean_v, k_res = half the trace)
    int startStep = (int) Math.round(avgStart / dt);   // time steps count from 0 here
    List<NamedObject> parts = new ArrayList<NamedObject>();
    parts.add(fluid);
    parts.add(plate);
    FieldFunction vel = function("Velocity");
    FieldFunction temp = function("Temperature");
    String[] comp = {"u", "v", "w"};
    for (int i = 0; i < 3; i++) {
      mean("mean_" + comp[i], vel.getComponentFunction(i), parts, startStep);
    }
    mean("mean_T", temp, parts, startStep);
    mean("mean_p", function("Pressure"), parts, startStep);
    mean("mean_eta", function("eta"), parts, startStep);
    mean("mean_tke", function("Turbulent Kinetic Energy"), parts, startStep);
    mean("mean_sdr", function("Specific Dissipation Rate"), parts, startStep);
    mean("mean_rho", function("Density"), parts, startStep);
    mean("mean_tvr", function("Turbulent Viscosity Ratio"), parts, startStep);
    FieldFunction gamma = optional("Intermittency");
    if (gamma != null) {
      mean("mean_gamma", gamma, parts, startStep);
    }
    mean("mean_tauw_x", function("Wall Shear Stress").getComponentFunction(0), parts, startStep);
    String[][] prods = {{"uu", "0", "0"}, {"vv", "1", "1"}, {"ww", "2", "2"},
                        {"uv", "0", "1"}, {"uw", "0", "2"}, {"vw", "1", "2"}};
    for (String[] pr : prods) {
      mean("mean_" + pr[0], product("prod_" + pr[0],
          "$${Velocity}[" + pr[1] + "]*$${Velocity}[" + pr[2] + "]",
          new Dimensions.Builder().length(2).time(-2).build()), parts, startStep);
    }
    mean("mean_TT", product("prod_TT", "$Temperature*$Temperature",
        new Dimensions.Builder().temperature(2).build()), parts, startStep);
    for (int i = 0; i < 3; i++) {
      mean("mean_" + comp[i] + "T", product("prod_" + comp[i] + "T",
          "$${Velocity}[" + i + "]*$Temperature",
          new Dimensions.Builder().length(1).time(-1).temperature(1).build()), parts, startStep);
    }

    // ---- time series on lines and the 5 point probes (tsEvery <= 0: none; DnsOutputs.java
    //      records the DNS point sets instead)
    if (tsEvery > 0) {
      timeSeries(fluid, vel, temp, startStep, tsEvery, tsDir);
      probes(fluid, vel);
    } else {
      log.append("no time-series lines or x/D probes (tsEvery <= 0)\n");
    }

    sim.println(log.toString());
    write("unsteady.txt");
    sim.saveState(sim.getSessionDir() + File.separator + sim.getPresentationName() + ".sim");
  }

  private void probes(Region fluid, FieldFunction vel) {
    List<Monitor> probes = new ArrayList<Monitor>();
    for (double xd : PROBE_XD) {
      String name = String.format("probe_xD%.0f", xd);
      PointPart pp = (PointPart) sim.getPartManager().hasObject(name);
      if (pp == null) {
        pp = sim.getPartManager().createPointPart(
            new Vector<Object>(Arrays.asList(fluid)), new DoubleVector(new double[] {xd * D, 0.0, 0.5 * D}));
        pp.setPresentationName(name);
      }
      probes.add(probe(name + "_u", vel.getComponentFunction(0), pp));
      probes.add(probe(name + "_w", vel.getComponentFunction(2), pp));
      probes.add(probe(name + "_T", function("Temperature"), pp));
    }
    if (sim.getPlotManager().hasObject("Probes") == null) {
      sim.getPlotManager().createMonitorPlot(probes, "Probes");
    }
    log.append("probes at x/D " + Arrays.toString(PROBE_XD) + ", y = 0, z = 0.5D: u, w, T\n");
  }

  @SuppressWarnings({"unchecked", "rawtypes"})
  private void constantCfl(CoupledImplicitSolver cis) {
    EnumeratedOption opt = cis.getSelectedCourantOption().getEnumeratedOption();
    cis.setSelectedCourantOption(new EnumeratedOptionInput(opt, CourantNumberControlOption.Type.CONSTANT_CFL));
  }

  private void mean(String name, FieldFunction ff, List<NamedObject> parts, int startStep) {
    FieldMeanMonitor m = (FieldMeanMonitor) sim.getMonitorManager().hasObject(name);
    if (m == null) {
      m = sim.getMonitorManager().createMonitor(FieldMeanMonitor.class);
      m.setPresentationName(name);
    }
    m.setFieldFunction(ff);
    m.getParts().setObjects(parts);
    StarUpdate u = m.getStarUpdate();
    u.getUpdateModeOption().setSelected(StarUpdateModeOption.Type.TIMESTEP);
    u.getTimeStepUpdateFrequency().setTimeSteps(1);
    u.getTimeStepUpdateFrequency().setStart(startStep);
    log.append(String.format("mean monitor %-9s of %-28s every time step from time step %d%n",
        name, ff.getPresentationName(), u.getTimeStepUpdateFrequency().getStart()));
  }

  // Wall-normal lines (z = 0 .. 3D, 0.25 mm) at approach and downstream
  // stations, centreline and mid-pitch, plus streamwise lines (x/D -10 .. 24,
  // 0.25D) for two-point correlations; one table over all of them, extracted
  // and written to <tsDir>/ts_<n>.csv every `every` time steps from `start`.
  private void timeSeries(Region fluid, FieldFunction vel, FieldFunction temp,
      int start, int every, String dir) {
    double S = 6 * D;
    double yMid = 0.485 * S;                 // mid-pitch, as PostProcess.java
    List<NamedObject> lines = new ArrayList<NamedObject>();
    for (double xd : TS_XD) {
      lines.add(line(String.format("ts_c_xD%.0f", xd), xd * D, 0, 0, xd * D, 0, 3 * D, 93, fluid));
      lines.add(line(String.format("ts_m_xD%.0f", xd), xd * D, yMid, 0, xd * D, yMid, 3 * D, 93, fluid));
    }
    double[][] sx = {{0, 0.5}, {0, 1.0}, {yMid, 0.1}, {yMid, 0.5}};
    String[] sxName = {"ts_sx_c_z0.5D", "ts_sx_c_z1D", "ts_sx_m_z0.1D", "ts_sx_m_z0.5D"};
    for (int i = 0; i < sx.length; i++) {
      lines.add(line(sxName[i], -10 * D, sx[i][0], sx[i][1] * D, 24 * D, sx[i][0], sx[i][1] * D, 136, fluid));
    }

    XyzInternalTable t = (XyzInternalTable) sim.getTableManager().hasObject("ts_lines");
    if (t == null) {
      t = sim.getTableManager().createTable(XyzInternalTable.class);
      t.setPresentationName("ts_lines");
    }
    t.setFieldFunctions(new ArrayList<FieldFunction>(Arrays.asList(
        vel.getComponentFunction(0), vel.getComponentFunction(1), vel.getComponentFunction(2),
        temp, function("Pressure"), function("Turbulent Kinetic Energy"),
        function("Specific Dissipation Rate"))));
    t.getParts().setObjects(lines);
    t.setExtractVertexData(true);
    TableUpdate tu = t.getTableUpdate();
    tu.getUpdateModeOption().setSelected(StarUpdateModeOption.Type.TIMESTEP);
    tu.getTimeStepUpdateFrequency().setTimeSteps(every);
    tu.getTimeStepUpdateFrequency().setStart(start);
    tu.setAutoExtract(true);
    tu.setSaveToFile(true);
    tu.setFilePath(dir);
    tu.setBaseFilename("ts");
    log.append("time series: table ts_lines, " + lines.size() + " lines, every "
        + tu.getTimeStepUpdateFrequency().getTimeSteps() + " time steps from time step "
        + tu.getTimeStepUpdateFrequency().getStart() + ", to " + tu.getFilePathString()
        + "/" + tu.getBaseFilename() + "_*.csv\n");
    log.append("  wall-normal z = 0..3D (94 points) at x/D " + Arrays.toString(TS_XD)
        + ", y = 0 and " + yMid + " m\n");
    log.append("  streamwise x/D -10..24 (137 points): " + Arrays.toString(sxName) + "\n");
  }

  private LinePart line(String name, double x0, double y0, double z0,
      double x1, double y1, double z1, int n, Region fluid) {
    LinePart lp = (LinePart) sim.getPartManager().hasObject(name);
    if (lp == null) {
      lp = sim.getPartManager().createLinePart();
      lp.setPresentationName(name);
    }
    lp.getInputParts().setObjects(fluid);
    lp.getStartCoordinate().setInternalVector(new DoubleVector(new double[] {x0, y0, z0}));
    lp.getEndCoordinate().setInternalVector(new DoubleVector(new double[] {x1, y1, z1}));
    lp.setResolution(n);
    return lp;
  }

  private FieldFunction product(String name, String definition, Dimensions dims) {
    UserFieldFunction f = (UserFieldFunction) sim.getFieldFunctionManager().hasObject(name);
    if (f == null) {
      f = sim.getFieldFunctionManager().createFieldFunction();
      f.setPresentationName(name);
    }
    f.setFunctionName(name);
    f.setDefinition(definition);
    f.setDimensions(dims);
    return f;
  }

  private FieldFunction optional(String presentationName) {
    for (FieldFunction f : sim.getFieldFunctionManager().getObjects()) {
      if (f.getPresentationName().equals(presentationName)) {
        return f;
      }
    }
    return null;
  }

  private Monitor probe(String name, FieldFunction ff, PointPart pp) {
    MaxReport r = (MaxReport) sim.getReportManager().hasObject(name);
    if (r == null) {
      r = sim.getReportManager().createReport(MaxReport.class);
      r.setPresentationName(name);
    }
    r.setFieldFunction(ff);
    r.getParts().setObjects(pp);
    Monitor m = sim.getMonitorManager().hasObject(name + " Monitor");
    if (m == null) {
      m = r.createMonitor();
    }
    m.getStarUpdate().getUpdateModeOption().setSelected(StarUpdateModeOption.Type.TIMESTEP);
    return m;
  }

  private FieldFunction function(String presentationName) {
    for (FieldFunction f : sim.getFieldFunctionManager().getObjects()) {
      if (f.getPresentationName().equals(presentationName)) {
        return f;
      }
    }
    throw new IllegalStateException("field function not found: " + presentationName);
  }

  private double dbl(String key, double def) {
    String v = System.getProperty(key);
    return v == null ? def : Double.parseDouble(v);
  }

  private void write(String name) {
    File file = new File(new File(resolvePath(".."), sim.getPresentationName()), name);
    try (PrintWriter pw = new PrintWriter(new FileWriter(file))) {
      pw.print(log.toString());
    } catch (IOException e) {
      sim.println("Could not write " + file.getPath() + ": " + e);
    }
  }
}
