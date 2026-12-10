// PostProcess.java -- post-processing of a converged case.
//
// 1. Boundary-layer line probes normal to the plate (z = 0 .. 0.04 m, 800
//    segments = 50 um spacing) every 1D from x/D = -14 to 24: at mid-pitch
//    (between jets) everywhere, on the centreline (through the jet) except over
//    the hole opening (x/D -1.01 .. 2.37). Each is exported as CSV.
// 2. Plate and hole wall data (eta, wall shear, y+, T) exported as CSV.
// 3. Flow scenes (eta, T, |U|, Mach, TKE, viscosity ratio, y+, wall shear;
//    centreline and cross-planes), saved in the sim and printed as PNGs.
// 4. Convergence plots as PNGs, final report values to reports.txt.
// Output: starccm/<sim name>/post/. Saves the sim (new parts, tables, scenes).
// Safe to re-run after more iterations: parts, tables and scenes are reused.
//
// batch: starccm+ -batch macros/PostProcess.java <case>.sim
//        -jvmargs -Dsave=false renders/exports without saving
//        -jvmargs -Dpost=<folder> writes to starccm/<sim name>/<folder> (default post)
//        -jvmargs -Dregions=all probes, sections and wall tables over every region (fluid + film after Gamma1.java);
//          default: region fluid only
//        -jvmargs -Dmean=true (URANS) uses the time averages of Unsteady.java's
//          mean monitors instead of the instantaneous fields, k = resolved +
//          modelled, and adds k_modelled (mean), k_resolved, uw_resolved, T_rms,
//          wT_resolved to the line probes; default folder post_mean

package macro;

import java.io.*;
import java.util.*;
import star.common.*;
import star.base.neo.*;
import star.base.report.*;
import star.vis.*;

public class PostProcess extends StarMacro {

  static final double D = 0.00775;          // metering hole diameter (m)
  static final double S = 6 * D;            // pitch (m)
  static final double Z_TOP = 0.04;         // probe height (m)
  static final int N_SEG = 800;             // probe resolution
  static final int W = 1600, H = 1000;      // image size (px)

  // probe stations, x/D: every 1D; centreline skips the hole opening
  static final int X_FIRST = -14, X_LAST = 24;
  static final double HOLE_LE = -1.01, HOLE_TE = 2.37;

  private Simulation sim;
  private Region fluid;
  private BoundaryManager bm;
  private File out;
  private boolean fresh;      // last scalarScene() call created the scene

  public void execute() {
    execute0();
  }

  private void execute0() {
    sim = getActiveSimulation();
    fluid = sim.getRegionManager().getRegion("fluid");
    bm = fluid.getBoundaryManager();
    boolean mean = "true".equals(System.getProperty("mean"));
    out = new File(new File(resolvePath(".."), sim.getPresentationName()),
        System.getProperty("post", mean ? "post_mean" : "post"));
    out.mkdirs();

    // ---- field functions (URANS -Dmean=true: the time averages from
    //      Unsteady.java's mean monitors, whose field functions are named
    //      <monitor>Monitor; k is then the total, resolved + modelled)
    FieldFunction u, w, rho, T, k, tvr, eta, tauX, gamma;
    FieldFunction yplus = function("Wall Y+");
    List<FieldFunction> extra = new ArrayList<FieldFunction>();
    if (mean) {
      u = meanOf("mean_u");
      w = meanOf("mean_w");
      rho = meanOf("mean_rho");
      T = meanOf("mean_T");
      tvr = meanOf("mean_tvr");
      eta = meanOf("mean_eta");
      tauX = meanOf("mean_tauw_x");
      gamma = optionalByFunctionName("mean_gammaMonitor");
      FieldFunction kMod = meanOf("mean_tke");
      FieldFunction kRes = derived("k_resolved", "0.5*(" + var("u", "u") + " + " + var("v", "v")
          + " + " + var("w", "w") + ")", new Dimensions.Builder().length(2).time(-2).build());
      k = derived("k_total", "$k_resolved + $mean_tkeMonitor",
          new Dimensions.Builder().length(2).time(-2).build());
      extra.add(kMod);
      extra.add(kRes);
      extra.add(derived("uw_resolved", var("u", "w"),
          new Dimensions.Builder().length(2).time(-2).build()));
      extra.add(derived("T_rms", "sqrt(max(0, $mean_TTMonitor - $mean_TMonitor*$mean_TMonitor))",
          new Dimensions.Builder().temperature(1).build()));
      extra.add(derived("wT_resolved", "$mean_wTMonitor - $mean_wMonitor*$mean_TMonitor",
          new Dimensions.Builder().length(1).time(-1).temperature(1).build()));
    } else {
      u = component("Velocity", 0);
      w = component("Velocity", 2);
      rho = function("Density");
      T = function("Temperature");
      k = function("Turbulent Kinetic Energy");
      tvr = function("Turbulent Viscosity Ratio");
      eta = function("eta");
      tauX = component("Wall Shear Stress", 0);
      gamma = optional("Intermittency");      // with the transition model
    }

    // ---- 1. boundary-layer probes
    List<FieldFunction> lineFf = new ArrayList<FieldFunction>(Arrays.asList(u, w, rho, T, k, tvr));
    if (gamma != null) {
      lineFf.add(gamma);
    }
    lineFf.addAll(extra);
    List<LinePart> probes = new ArrayList<LinePart>();
    for (int xd = X_FIRST; xd <= X_LAST; xd++) {
      if (xd < HOLE_LE || xd > HOLE_TE) {
        probes.add(probe("bl_c_xD" + xd, xd * D, 0.0, lineFf));
      }
      probes.add(probe("bl_m_xD" + xd, xd * D, 0.485 * S, lineFf));
    }

    // ---- 2. wall data
    table("wall_plate", Arrays.asList(eta, tauX, yplus, T, rho),
        bnds("plate_wall"), false);
    table("wall_hole", Arrays.asList(tauX, yplus, T),
        bnds("hole_wall"), false);

    // ---- 3. scenes
    PlaneSection yCut = plane("section_y0", new double[] {0, 0, 0}, new double[] {0, 1, 0});
    List<NamedObject> plate = bnds("plate_wall");
    List<NamedObject> walls = new ArrayList<NamedObject>(bnds("plate_wall"));
    walls.addAll(bnds("hole_wall"));

    double[] TOP = {0, 0, 1};
    double[] SIDE = {0, -1, 0};
    double[][] centreViews = {
        {0.004, 0, -0.004, 1.6 * D},      // hole and exit
        {0.035, 0, 0.012, 0.045},         // jet near field
        {0.035, 0, 0.0, 0.1},             // whole domain
    };
    String[] centreNames = {"hole", "near", "domain"};

    Scene s = scalarScene("P01 eta plate", eta, plate, 0.0, 1.0);
    if (s != null) {
      if (fresh) {
        PartDisplayer pr = s.getDisplayerManager().createPartDisplayer("probes");
        pr.getInputParts().setObjects(probes);
        pr.setSurface(false);
        pr.setOutline(true);
      }
      view(s, new double[] {0.055, 0, 0}, TOP, 0.055, new double[] {0, 1, 0});
      print(s, "P01_eta_plate");
      view(s, new double[] {0.02, 0, 0}, TOP, 3 * D, new double[] {0, 1, 0});
      print(s, "P01_eta_plate_near");
    }
    centre("P02 Temperature centreline", T, yCut, 199.0, 300.0, centreViews, centreNames);
    centre("P03 Velocity x centreline", u, yCut, Double.NaN, Double.NaN, centreViews, centreNames);
    centre("P04 TKE centreline", k, yCut, Double.NaN, Double.NaN, centreViews, centreNames);
    centre("P05 Viscosity ratio centreline", tvr, yCut, Double.NaN, Double.NaN,
        centreViews, centreNames);
    centre("P06 Mach centreline", function("Mach Number"), yCut, Double.NaN, Double.NaN,
        centreViews, centreNames);

    for (double xd : new double[] {1, 5, 10}) {
      PlaneSection xp = plane("section_xD" + fmt(xd),
          new double[] {xd * D, 0, 0}, new double[] {1, 0, 0});
      crossPlane("P07 TKE x/D=" + fmt(xd), k, xp, xd);
      crossPlane("P08 eta x/D=" + fmt(xd), eta, xp, xd);
    }

    s = scalarScene("P09 Wall y+", yplus, walls, 0.0, 1.5);
    if (s != null) {
      view(s, new double[] {0.03, 0, 0}, TOP, 0.04, new double[] {0, 1, 0});
      print(s, "P09_yplus_plate");
      view(s, new double[] {-0.03, 0, -0.03}, new double[] {-0.8, -1.2, -0.6}, 6 * D);
      print(s, "P09_yplus_hole_from_below");
    }
    s = scalarScene("P10 Wall shear x plate", tauX, plate, -5.0, 30.0);
    if (s != null) {
      view(s, new double[] {0.055, 0, 0}, TOP, 0.055, new double[] {0, 1, 0});
      print(s, "P10_wall_shear_x_plate");
      view(s, new double[] {0.02, 0, 0}, TOP, 3 * D, new double[] {0, 1, 0});
      print(s, "P10_wall_shear_x_plate_near");
    }

    // ---- 4. plots and reports
    for (StarPlot p : sim.getPlotManager().getObjects()) {
      String f = new File(out, "plot_" + p.getPresentationName().replace(' ', '_') + ".png").getPath();
      p.encode(f, "png", W, H);
    }
    try (PrintWriter pw = new PrintWriter(new FileWriter(new File(out, "reports.txt")))) {
      for (Report r : sim.getReportManager().getObjects()) {
        pw.println(r.getPresentationName() + " = " + r.getReportMonitorValue()
            + " " + r.getUnits().getPresentationName());
      }
    } catch (IOException e) {
      sim.println("reports.txt: " + e);
    }

    if (!"false".equals(System.getProperty("save"))) {
      sim.saveState(sim.getSessionDir() + File.separator
          + sim.getPresentationName() + ".sim");
    }
  }

  // ------------------------------------------------------------- probes/tables
  private LinePart probe(String name, double x, double y, List<FieldFunction> ffs) {
    LinePart lp = (LinePart) sim.getPartManager().hasObject(name);
    if (lp == null) {
      lp = sim.getPartManager().createLinePart();
      lp.setPresentationName(name);
    }
    lp.getInputParts().setObjects(regs());
    lp.getStartCoordinate().setInternalVector(new DoubleVector(new double[] {x, y, 0.0}));
    lp.getEndCoordinate().setInternalVector(new DoubleVector(new double[] {x, y, Z_TOP}));
    lp.setResolution(N_SEG);
    table(name, ffs, lp, true);
    return lp;
  }

  // -Dregions=all: every region (two-region sim after Gamma1.java: fluid + film); default: region fluid only
  private List<NamedObject> regs() {
    List<NamedObject> l = new ArrayList<NamedObject>();
    if ("all".equals(System.getProperty("regions"))) {
      l.addAll(sim.getRegionManager().getRegions());
    } else {
      l.add(fluid);
    }
    return l;
  }

  // boundaries called bn: region fluid only (default), or of every region that has one (-Dregions=all)
  private List<NamedObject> bnds(String bn) {
    List<NamedObject> l = new ArrayList<NamedObject>();
    if ("all".equals(System.getProperty("regions"))) {
      for (Region r : sim.getRegionManager().getRegions()) {
        if (r.getBoundaryManager().has(bn)) {
          l.add(r.getBoundaryManager().getBoundary(bn));
        }
      }
    } else {
      l.add(bm.getBoundary(bn));
    }
    return l;
  }

  private void table(String name, List<FieldFunction> ffs, NamedObject part, boolean vertex) {
    table(name, ffs, Arrays.asList(part), vertex);
  }

  private void table(String name, List<FieldFunction> ffs, Collection<? extends NamedObject> part,
      boolean vertex) {
    String tname = "tab_" + name;
    XyzInternalTable t = (XyzInternalTable) sim.getTableManager().hasObject(tname);
    if (t == null) {
      t = sim.getTableManager().createTable(XyzInternalTable.class);
      t.setPresentationName(tname);
    }
    t.setFieldFunctions(new ArrayList<FieldFunction>(ffs));
    t.getParts().setObjects(part);
    t.setExtractVertexData(vertex);
    t.extract();
    String f = new File(out, name + ".csv").getPath();
    t.export(f, ",");
    sim.println("exported " + f + " (" + t.getRowCount() + " rows)");
  }

  // ------------------------------------------------------------------ scenes
  private void centre(String name, FieldFunction ff, Part part, double lo, double hi,
      double[][] views, String[] names) {
    Scene s = scalarScene(name, ff, Arrays.asList(part), lo, hi);
    if (s == null) {
      return;
    }
    String file = name.replace(' ', '_');
    for (int i = 0; i < views.length; i++) {
      double[] v = views[i];
      view(s, new double[] {v[0], v[1], v[2]}, new double[] {0, -1, 0}, v[3]);
      print(s, file + "_" + names[i]);
    }
  }

  private void crossPlane(String name, FieldFunction ff, Part part, double xd) {
    boolean isEta = ff.getPresentationName().equals("eta");
    Scene s = scalarScene(name, ff, Arrays.asList(part),
        isEta ? 0.0 : Double.NaN, isEta ? 1.0 : Double.NaN);
    if (s == null) {
      return;
    }
    // looking upstream (camera downstream of the plane), full pitch, z 0..~2.8 cm
    view(s, new double[] {xd * D, 0, 0.012}, new double[] {1, 0, 0}, 0.0155);
    print(s, name.replace(' ', '_').replace('/', '_'));
  }

  // Scene with one scalar displayer; fixed range when lo/hi are numbers.
  // An existing scene of that name is reused as it is (re-rendered).
  private Scene scalarScene(String name, FieldFunction ff, Collection<? extends NamedObject> parts,
      double lo, double hi) {
    Scene old = (Scene) sim.getSceneManager().hasObject(name);
    fresh = old == null;
    if (!fresh) {
      return old;
    }
    Scene s = sim.getSceneManager().createScene();
    s.setPresentationName(name);
    ScalarDisplayer sd = s.getDisplayerManager().createScalarDisplayer(ff.getPresentationName());
    sd.getInputParts().setObjects(parts);
    sd.getScalarDisplayQuantity().setFieldFunction(ff);
    if (!Double.isNaN(lo)) {
      sd.getScalarDisplayQuantity().setRangeMin(lo);
      sd.getScalarDisplayQuantity().setRangeMax(hi);
    }
    return s;
  }

  private PlaneSection plane(String name, double[] origin, double[] normal) {
    PlaneSection p = (PlaneSection) sim.getPartManager().hasObject(name);
    if (p == null) {
      p = sim.getPartManager().createPlaneSection();
      p.setPresentationName(name);
    }
    p.getInputParts().setObjects(regs());
    p.setOrigin(new DoubleVector(origin));
    p.setOrientation(new DoubleVector(normal));
    return p;
  }

  private void view(Scene s, double[] focal, double[] dir, double scale) {
    double[] up = Math.abs(dir[2]) > 0.99 ? new double[] {0, 1, 0} : new double[] {0, 0, 1};
    view(s, focal, dir, scale, up);
  }

  private void view(Scene s, double[] focal, double[] dir, double scale, double[] up) {
    double n = Math.sqrt(dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]);
    double[] pos = new double[3];
    for (int i = 0; i < 3; i++) {
      pos[i] = focal[i] + dir[i] / n;
    }
    s.getCurrentView().setInput(new DoubleVector(focal), new DoubleVector(pos),
        new DoubleVector(up), scale, 1);
  }

  private void print(Scene s, String file) {
    File f = new File(out, file + ".png");
    s.printAndWait(f.getPath(), 1, W, H);
    sim.println("wrote " + f.getPath());
  }

  // -------------------------------------------------------- field functions
  private FieldFunction function(String presentationName) {
    for (FieldFunction f : sim.getFieldFunctionManager().getObjects()) {
      if (f.getPresentationName().equals(presentationName)) {
        return f;
      }
    }
    throw new IllegalStateException("field function not found: " + presentationName);
  }

  private FieldFunction optional(String presentationName) {
    for (FieldFunction f : sim.getFieldFunctionManager().getObjects()) {
      if (f.getPresentationName().equals(presentationName)) {
        return f;
      }
    }
    return null;
  }

  // field function of an Unsteady.java mean monitor
  private FieldFunction meanOf(String monitor) {
    FieldFunction f = optionalByFunctionName(monitor + "Monitor");
    if (f == null) {
      throw new IllegalStateException("no mean field " + monitor + " (run Unsteady.java)");
    }
    return f;
  }

  private FieldFunction optionalByFunctionName(String name) {
    for (FieldFunction f : sim.getFieldFunctionManager().getObjects()) {
      if (name.equals(f.getFunctionName())) {
        return f;
      }
    }
    return null;
  }

  // resolved covariance <a'b'> = <ab> - <a><b>
  private static String var(String a, String b) {
    return "($mean_" + a + b + "Monitor - $mean_" + a + "Monitor*$mean_" + b + "Monitor)";
  }

  private FieldFunction derived(String name, String definition, Dimensions dims) {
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

  private FieldFunction component(String vector, int i) {
    return (FieldFunction) ((PrimitiveFieldFunction) function(vector)).getComponentFunction(i);
  }

  private static String fmt(double v) {
    return v == Math.rint(v) ? String.valueOf((int) v) : String.valueOf(v);
  }
}
