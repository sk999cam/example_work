// DnsOutputs.java -- URANS outputs at the DNS sample points (run after Unsteady.java).
//
// The DNS (4dns_cpu_eff_tke.f90, C50b_BR15) samples rho u v w T at fixed point sets: probes (174)
// and the approach BL profile bl_m2p3 (120) every 10 DNS steps, planes piv_cl, piv_x4, cl, x4, x10,
// z000 (the wall plane, from C50b job 6), z010, z050, z100 every 0.1 D/U, and the plate (slice_wall_*, every 500 steps). Here:
//  - every DNS point set becomes an Arbitrary Probe "ap_<name>" on the fluid region, from
//    <pointsDir>/pts_<name>.stl (starccm/python/make_urans_points.py: the DNS points as the
//    vertices of an STL; the probe samples at the vertices; a CSV point file gives no points, and
//    solution histories do not accept point sets). STAR gives the value of the cell holding each
//    vertex. The URANS mesh is the DNS grid (rans_50M_Lm25b).
//  - solution histories (binary .simh in <histDir>), each with its own update:
//      hist_probes  ap_probes + ap_bl_m2p3, every -DprobeEvery (1) time steps from time step 0
//      hist_cl      ap_cl + ap_piv_cl            \
//      hist_x       ap_x4 + ap_x10 + ap_piv_x4    |  every -DplaneEvery (5) time steps
//      hist_z000, hist_z010, hist_z050, hist_z100 /  from -DplaneStart (avgStart/dt)
//      hist_plate   boundary plate_wall, every -DplateEvery (5) time steps from time step 0
//    fields: Density, Velocity, Temperature, Pressure, Turbulent Kinetic Energy, Specific
//    Dissipation Rate, Intermittency (plate: Temperature, Wall Shear Stress, eta)
//    No region is recorded (only the probes / the plate boundary).
// Defaults: Δt 2e-6 s, so 5 steps = 1e-5 s = 0.111 D/U (DNS 0.1 D/U); plane start = 2 FT.
// Read-back to starccm/<sim name>/dns_outputs.txt. Saves the sim in place (-Dsave=false: not).
// -Dsets=<name>[,<name>...]: only these point sets, and only the histories whose point sets are all
//   among them (the plate is left alone); for adding a set to a running case, e.g. -Dsets=z000 as a
//   pre-run macro (PRE=) of the next job. Read-back then to dns_outputs_<sets>.txt.
// -Dcheck=<dir>: also write each set's probe at the current solution (cell values, X Y Z) to
//   <dir>/check_<name>.csv, to count the points STAR located (compare with pts_<name>.csv).
//
// batch: starccm+ -batch macros/DnsOutputs.java <case>.sim   (-DpointsDir=... -DhistDir=...)

package macro;

import java.io.*;
import java.util.*;
import star.common.*;
import star.base.neo.*;
import star.post.*;
import star.vis.*;

public class DnsOutputs extends StarMacro {

  private Simulation sim;
  private final StringBuilder log = new StringBuilder();

  public void execute() {
    sim = getActiveSimulation();
    // relative paths are taken from the sim's directory (resolvePath would use the macro's)
    String pointsDir = abs(System.getProperty("pointsDir", "points"));
    String histDir = abs(System.getProperty("histDir", "history"));
    int probeEvery = Integer.parseInt(System.getProperty("probeEvery", "1"));
    int planeEvery = Integer.parseInt(System.getProperty("planeEvery", "5"));
    int plateEvery = Integer.parseInt(System.getProperty("plateEvery", "5"));
    int planeStart = Integer.parseInt(System.getProperty("planeStart", "3592"));
    boolean save = Boolean.parseBoolean(System.getProperty("save", "true"));
    String check = System.getProperty("check");
    String setsArg = System.getProperty("sets");
    new File(histDir).mkdirs();

    Region fluid = sim.getRegionManager().getRegion("fluid");
    Map<String, ArbitraryProbe> ps = new LinkedHashMap<String, ArbitraryProbe>();
    for (String n : new String[] {"probes", "bl_m2p3", "piv_cl", "piv_x4", "cl", "x4", "x10",
                                  "z000", "z010", "z050", "z100"}) {
      if (setsArg == null || Arrays.asList(setsArg.split(",")).contains(n)) {
        ps.put(n, probe(n, pointsDir + File.separator + "pts_" + n + ".stl", fluid));
      }
    }

    List<FieldFunction> flow = new ArrayList<FieldFunction>();
    for (String f : new String[] {"Density", "Velocity", "Temperature", "Pressure",
                                  "Turbulent Kinetic Energy", "Specific Dissipation Rate"}) {
      flow.add(function(f));
    }
    FieldFunction gamma = optional("Intermittency");
    if (gamma != null) {
      flow.add(gamma);
    }

    history("hist_probes", histDir, sets(ps, "probes", "bl_m2p3"), flow, probeEvery, 0);
    history("hist_cl", histDir, sets(ps, "cl", "piv_cl"), flow, planeEvery, planeStart);
    history("hist_x", histDir, sets(ps, "x4", "x10", "piv_x4"), flow, planeEvery, planeStart);
    for (String z : new String[] {"z000", "z010", "z050", "z100"}) {
      history("hist_" + z, histDir, sets(ps, z), flow, planeEvery, planeStart);
    }
    if (setsArg == null) {
      Boundary plate = fluid.getBoundaryManager().getBoundary("plate_wall");
      List<FieldFunction> wall = new ArrayList<FieldFunction>(Arrays.asList(
          function("Temperature"), function("Wall Shear Stress"), function("eta")));
      history("hist_plate", histDir, Arrays.asList((NamedObject) plate), wall, plateEvery, 0);
    }
    if (check != null) {
      for (Map.Entry<String, ArbitraryProbe> e : ps.entrySet()) {
        checkTable(e.getKey(), e.getValue(), abs(check));
      }
    }

    sim.println(log.toString());
    write(setsArg == null ? "dns_outputs.txt" : "dns_outputs_" + setsArg.replace(',', '_') + ".txt");
    if (save) {
      sim.saveState(sim.getSessionDir() + File.separator + sim.getPresentationName() + ".sim");
    }
  }

  // the probes of a history, or null when one of them is not among the selected sets
  private List<NamedObject> sets(Map<String, ArbitraryProbe> ps, String... names) {
    List<NamedObject> l = new ArrayList<NamedObject>();
    for (String n : names) {
      if (!ps.containsKey(n)) {
        return null;
      }
      l.add(ps.get(n));
    }
    return l;
  }

  private void checkTable(String name, ArbitraryProbe p, String dir) {
    new File(dir).mkdirs();
    XyzInternalTable t = sim.getTableManager().createTable(XyzInternalTable.class);
    t.setPresentationName("check_" + name);
    t.setObjects(new ArrayList<NamedObject>(Arrays.asList((NamedObject) p)));
    t.setFieldFunctions(new ArrayList<FieldFunction>(Arrays.asList(function("Temperature"))));
    t.setExtractVertexData(false);
    t.extract();
    String f = new File(dir, "check_" + name + ".csv").getPath();
    t.export(f, ",");
    sim.getTableManager().deleteChildren(Arrays.asList((Table) t));
    log.append(String.format("check   ap_%-8s -> %s%n", name, f));
  }

  private ArbitraryProbe probe(String name, String stl, Region fluid) {
    ArbitraryProbe p = (ArbitraryProbe) sim.getPartManager().hasObject("ap_" + name);
    if (p == null) {
      p = sim.getPartManager().createArbitraryProbe(new Vector<Object>(Arrays.asList(fluid)), stl);
      p.setPresentationName("ap_" + name);
    }
    log.append(String.format("probe ap_%-8s from %s (%s)%n", name, p.getFileSettings().getFilePath(),
        p.getFileSettings().getUnits()));
    return p;
  }

  private void history(String name, String dir, List<NamedObject> inputs, List<FieldFunction> ffs,
      int every, int start) {
    if (inputs == null) {
      return;
    }
    SolutionHistoryManager shm = sim.get(SolutionHistoryManager.class);
    SolutionHistory h = null;
    for (SolutionHistory q : shm.getObjects()) {
      if (q.getPresentationName().equals(name)) {
        h = q;
      }
    }
    if (h == null) {
      h = shm.createForFile(dir + File.separator + name + ".simh", false, false);
      h.setPresentationName(name);
    }
    h.getRegions().setObjects();
    h.getInputs().setObjects(inputs);
    h.setFunctions(ffs);
    h.setAutoRecord(true);
    StarUpdate u = h.getUpdate();
    u.getUpdateModeOption().setSelected(StarUpdateModeOption.Type.TIMESTEP);
    u.getTimeStepUpdateFrequency().setTimeSteps(every);
    u.getTimeStepUpdateFrequency().setStart(start);
    List<String> in = new ArrayList<String>();
    for (NamedObject o : h.getInputs().getObjects()) {
      in.add(o.getPresentationName());
    }
    List<String> fn = new ArrayList<String>();
    for (FieldFunction f : h.getFunctions()) {
      fn.add(f.getPresentationName());
    }
    log.append(String.format("%-12s %s: inputs %s, regions %d, every %d time steps from %d, "
        + "compression %s; fields %s%n", name, h.getPath(), in, h.getRegions().getObjects().size(),
        u.getTimeStepUpdateFrequency().getTimeSteps(), u.getTimeStepUpdateFrequency().getStart(),
        h.getCompressionModeEnum(), fn));
  }

  private String abs(String path) {
    File f = new File(path);
    return f.isAbsolute() ? path : new File(sim.getSessionDir(), path).getPath();
  }

  private FieldFunction optional(String presentationName) {
    for (FieldFunction f : sim.getFieldFunctionManager().getObjects()) {
      if (f.getPresentationName().equals(presentationName)) {
        return f;
      }
    }
    return null;
  }

  private FieldFunction function(String presentationName) {
    FieldFunction f = optional(presentationName);
    if (f == null) {
      throw new IllegalStateException("field function not found: " + presentationName);
    }
    return f;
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
