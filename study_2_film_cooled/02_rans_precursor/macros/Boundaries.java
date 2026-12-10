// Boundaries.java -- setup doc step 8: boundary types and values.
//
// Pressures are gauge, relative to the reference pressure 76596.2 Pa.
// Values are set in default (SI) units and read back with their units into
// starccm/<sim name>/boundaries.txt. Saves the sim in place.
// The periodic pair is handled by the interface (Periodic.java).
//
// Inlet: total pressure follows a laminar Blasius profile (Re_theta = 130 at
// the inlet, ~180 at the hole), from blasius_inlet.csv next to this macro
// (python/blasius_inlet.py): table "blasius_inlet", field function
// "p0_inlet_blasius" = interpolateTable(z), pressure units. Edge value 3403.8 Pa.
//
// Turbulence at the inlets (defaults = the original cases): freestream TI 1 %,
// coolant TI 5 %, both with viscosity ratio 10. Options:
//   -DtiFs=<0..1> -DlenFs=<m>      freestream inlet (and outlet backflow); a
//                                  length scale > 0 switches to TI + length scale
//   -DtiCool=<0..1> -DlenCool=<m>  reservoir inlet, the same way
//   -DtiProfile=true               freestream inlet TI only outside the inlet BL:
//                                  0.1 % below the Blasius inlet delta99
//                                  (3.20 mm), cosine ramp to tiFs at 1.5 delta99
//                                  (needs lenFs); no turbulence injected into the BL
//   -Dambient=false|true|freestream
//                                  false (default): no ambient sources.
//                                  true: STAR's SST ambient source terms in
//                                  "fluid", levels from the inlet (they also act
//                                  inside the boundary layer).
//                                  freestream: the same Spalart-Rumsey terms as
//                                  user sources, k: rho beta* w_amb k_amb,
//                                  omega: rho beta2 w_amb^2, with k_amb, w_amb
//                                  from tiFs, lenFs and U_REF, masked to the
//                                  freestream: z > 0 and |U| > 0.99 U_REF (linear
//                                  ramp from 0.97). Off in the BL, hole and jet
//                                  wake. U_REF is the ZPG freestream speed, so use
//                                  it with -Dtop=pressure
//   -Dtop=symmetry|pressure        fs_top: symmetry plane (default, a closed duct:
//                                  the freestream accelerates downstream of the
//                                  jet) or a pressure boundary at the outlet's
//                                  0 Pa gauge, so displaced flow leaves through
//                                  the top and the freestream is ZPG; backflow
//                                  static T and turbulence as the outlet, backflow
//                                  direction extrapolated from the interior (the
//                                  flow along the top is tangential; boundary-
//                                  normal inflow would carry no x-momentum),
//                                  backflow pressure static
//
// batch: starccm+ -batch macros/Boundaries.java [-jvmargs "-Dp0cool=<Pa> ..."] <case>.sim

package macro;

import java.io.*;
import java.util.*;
import star.common.*;
import star.base.neo.*;
import star.base.report.*;
import star.flow.*;
import star.energy.*;
import star.turbulence.*;
import star.kwturb.*;

public class Boundaries extends StarMacro {

  // ---- case_params.txt
  static final double P0_INLET  = 3403.8;    // Pa gauge (80000 abs), edge of the Blasius profile
  static final double T0_INLET  = 300.0;     // K
  static final double P_OUTLET  = 0.0;       // Pa gauge (76596.2 abs)
  static final double T_BACK    = 296.3;     // K, outlet backflow static T
  // Plenum total pressure, tuned per case to reach the target blowing ratio
  // (fit mdot^2 = k (p0 - p_e) through two runs, then rescale).
  // -Dp0cool=<Pa gauge> overrides it (rans_5M_Lm25, 2.5D metering: 3400).
  static final double P0_COOL   =
      Double.parseDouble(System.getProperty("p0cool", "4470.0"));   // Pa gauge (81066.2 abs)
  static final double T0_COOL   = 199.02;    // K
  static final double TI_FS     = prop("tiFs", 0.01);      // freestream turbulence intensity
  static final double LEN_FS    = prop("lenFs", 0.0);      // m; 0 = use TVR
  static final double TI_COOL   = prop("tiCool", 0.05);    // coolant turbulence intensity
  static final double LEN_COOL  = prop("lenCool", 0.0);    // m; 0 = use TVR
  static final String AMBIENT   = System.getProperty("ambient", "false");
  static final boolean TI_PROFILE = Boolean.parseBoolean(System.getProperty("tiProfile", "false"));
  static final double DELTA_IN  = 3.20e-3;   // m, Blasius delta99 at the inlet (blasius_inlet.py 130)
  static final double TI_MIN    = 0.001;     // inlet TI inside the BL with tiProfile
  static final double U_REF     = 86.28;     // m/s, ZPG freestream (case_params vin)
  static final double BETA_STAR = 0.09, BETA2 = 0.0828;   // SST constants (freestream: F1 = 0)
  static final String TOP      = System.getProperty("top", "symmetry");
  static final double TVR       = 10.0;      // viscosity ratio, when no length scale is given

  private final StringBuilder log = new StringBuilder();

  public void execute() {
    execute0();
  }

  private void execute0() {
    Simulation sim = getActiveSimulation();
    BoundaryManager bm = sim.getRegionManager().getRegion("fluid").getBoundaryManager();

    Boundary inlet = bm.getBoundary("inlet");
    inlet.setBoundaryType(StagnationBoundary.class);
    blasiusInlet(sim, inlet);
    scalar(inlet, TotalTemperatureProfile.class, T0_INLET, "total temperature");
    direction(inlet);
    if (TI_PROFILE) {
      tiProfile(sim, inlet);
    } else {
      turbulence(inlet, TI_FS, LEN_FS);
    }

    Boundary outlet = bm.getBoundary("outlet");
    outlet.setBoundaryType(PressureBoundary.class);
    scalar(outlet, StaticPressureProfile.class, P_OUTLET, "static pressure (gauge)");
    scalar(outlet, StaticTemperatureProfile.class, T_BACK, "backflow static temperature");
    turbulence(outlet, TI_FS, LEN_FS);

    Boundary cool = bm.getBoundary("reservoir_inlet");
    cool.setBoundaryType(StagnationBoundary.class);
    scalar(cool, TotalPressureProfile.class, P0_COOL, "total pressure (gauge)");
    scalar(cool, TotalTemperatureProfile.class, T0_COOL, "total temperature");
    direction(cool);
    turbulence(cool, TI_COOL, LEN_COOL);

    ambient(sim, sim.getRegionManager().getRegion("fluid"), inlet);

    Boundary top = bm.getBoundary("fs_top");
    if (TOP.equals("pressure")) {
      top.setBoundaryType(PressureBoundary.class);
      scalar(top, StaticPressureProfile.class, P_OUTLET, "static pressure (gauge)");
      scalar(top, StaticTemperatureProfile.class, T_BACK, "backflow static temperature");
      turbulence(top, TI_FS, LEN_FS);
      BackflowSpecification bf = top.getConditions().get(BackflowSpecification.class);
      bf.getBackflowVelocityDirectionOption()
          .setSelected(BackflowVelocityDirectionOption.Type.EXTRAPOLATED);
      bf.getReversedFlowPressureOption().setSelected(ReversedFlowPressureOption.Type.STATIC);
      log.append("fs_top: pressure boundary (ZPG top), backflow direction extrapolated, "
          + "backflow pressure static\n");
    } else if (TOP.equals("symmetry")) {
      top.setBoundaryType(SymmetryBoundary.class);
      log.append("fs_top: symmetry\n");
    } else {
      throw new IllegalArgumentException("-Dtop must be symmetry or pressure, not " + TOP);
    }

    for (String name : new String[] {"plate_wall", "hole_wall"}) {
      Boundary w = bm.getBoundary(name);
      w.setBoundaryType(WallBoundary.class);
      w.getConditions().get(WallThermalOption.class).setSelected(WallThermalOption.Type.ADIABATIC);
      log.append(name + ": wall, no-slip, adiabatic\n");
    }

    log.append("\nboundary types:\n");
    for (Boundary b : bm.getBoundaries()) {
      log.append(String.format("  %-34s %s%n", b.getPresentationName(),
          b.getBoundaryType().getPresentationName()));
    }

    write(sim, "boundaries.txt");
    sim.saveState(sim.getSessionDir() + File.separator
        + sim.getPresentationName() + ".sim");
  }

  private void blasiusInlet(Simulation sim, Boundary inlet) {
    Table table = (Table) sim.getTableManager().hasObject("blasius_inlet");
    if (table == null) {
      table = sim.getTableManager().createFromFile(resolvePath("blasius_inlet.csv"));
      table.setPresentationName("blasius_inlet");
    }
    UserFieldFunction ff = (UserFieldFunction) sim.getFieldFunctionManager().hasObject("p0_inlet_blasius");
    if (ff == null) {
      ff = sim.getFieldFunctionManager().createFieldFunction();
      ff.setPresentationName("p0_inlet_blasius");
    }
    ff.setFunctionName("p0_inlet_blasius");
    ff.setDimensions(new Dimensions.Builder().pressure(1).build());
    ff.setDefinition("interpolateTable(@Table(\"blasius_inlet\"), \"z\", LINEAR, \"p0\", $${Centroid}[2])");

    TotalPressureProfile p0 = inlet.getValues().get(TotalPressureProfile.class);
    p0.setMethod(FunctionScalarProfileMethod.class);
    p0.getMethod(FunctionScalarProfileMethod.class).setFieldFunction(ff);

    // read back: the function's range over the inlet faces
    log.append("inlet: total pressure (gauge) = Blasius profile, table "
        + table.getRowCount() + " rows, min " + extreme(sim, MinReport.class, ff, inlet)
        + " / max " + extreme(sim, MaxReport.class, ff, inlet) + " Pa\n");
  }

  private double extreme(Simulation sim, Class<? extends Report> cls, FieldFunction ff, Boundary b) {
    String name = (cls == MinReport.class ? "inlet_p0_min" : "inlet_p0_max");
    ScalarReport r = (ScalarReport) sim.getReportManager().hasObject(name);
    if (r == null) {
      r = (ScalarReport) sim.getReportManager().createReport(cls);
      r.setPresentationName(name);
    }
    r.setFieldFunction(ff);
    r.getParts().setObjects(b);
    return r.getReportMonitorValue();
  }

  private void scalar(Boundary b, Class<? extends ScalarProfile> cls, double value, String label) {
    ScalarPhysicalQuantity q = b.getValues().get(cls)
        .getMethod(ConstantScalarProfileMethod.class).getQuantity();
    q.setValue(value);
    log.append(String.format("%s: %-28s %-12.6g %s%n", b.getPresentationName(), label,
        q.getInternalValue(), q.getUnits().getPresentationName()));
  }

  private void direction(Boundary b) {
    b.getConditions().get(FlowDirectionOption.class)
        .setSelected(FlowDirectionOption.Type.BOUNDARY_NORMAL);
    log.append(b.getPresentationName() + ": flow direction boundary-normal\n");
  }

  private void turbulence(Boundary b, double ti, double len) {
    if (len > 0.0) {
      b.getConditions().get(KwTurbSpecOption.class)
          .setSelected(KwTurbSpecOption.Type.INTENSITY_LENGTH_SCALE);
      scalar(b, TurbulenceIntensityProfile.class, ti, "turbulence intensity");
      scalar(b, TurbulentLengthScaleProfile.class, len, "turbulent length scale");
    } else {
      b.getConditions().get(KwTurbSpecOption.class)
          .setSelected(KwTurbSpecOption.Type.INTENSITY_VISCOSITY_RATIO);
      scalar(b, TurbulenceIntensityProfile.class, ti, "turbulence intensity");
      scalar(b, TurbulentViscosityRatioProfile.class, TVR, "viscosity ratio");
    }
  }

  // Inlet TI profile: TI_MIN inside the inlet BL, cosine ramp to TI_FS between
  // delta99 and 1.5 delta99; constant length scale LEN_FS.
  private void tiProfile(Simulation sim, Boundary inlet) {
    if (LEN_FS <= 0.0) {
      throw new IllegalArgumentException("-DtiProfile=true needs -DlenFs");
    }
    String r = String.format("min(max(($${Centroid}[2] - %g) / %g, 0), 1)", DELTA_IN, 0.5 * DELTA_IN);
    UserFieldFunction ff = userFunction(sim, "ti_inlet_profile", String.format(
        "%g + (%g - %g) * 0.5 * (1 - cos(3.141592653589793 * %s))", TI_MIN, TI_FS, TI_MIN, r),
        new Dimensions.Builder().build());
    inlet.getConditions().get(KwTurbSpecOption.class)
        .setSelected(KwTurbSpecOption.Type.INTENSITY_LENGTH_SCALE);
    TurbulenceIntensityProfile ti = inlet.getValues().get(TurbulenceIntensityProfile.class);
    ti.setMethod(FunctionScalarProfileMethod.class);
    ti.getMethod(FunctionScalarProfileMethod.class).setFieldFunction(ff);
    scalar(inlet, TurbulentLengthScaleProfile.class, LEN_FS, "turbulent length scale");
    log.append(String.format("inlet: turbulence intensity = profile, %.4f below z = %.2f mm "
        + "(inlet delta99), cosine ramp to %.4f at %.2f mm; on the inlet faces min %s / max %s%n",
        TI_MIN, DELTA_IN * 1e3, TI_FS, 1.5 * DELTA_IN * 1e3,
        extreme(sim, MinReport.class, ff, inlet), extreme(sim, MaxReport.class, ff, inlet)));
  }

  // SST ambient source terms: none, STAR's ambient option (whole region), or
  // user sources masked to the freestream.
  private void ambient(Simulation sim, Region fluid, Boundary inlet) {
    TwoEquationTurbulenceUserSourceOption opt =
        fluid.getConditions().get(TwoEquationTurbulenceUserSourceOption.class);
    if (AMBIENT.equals("true")) {
      opt.setSelected(TwoEquationTurbulenceUserSourceOption.Type.AMBIENT);
      fluid.getValues().get(AmbientTurbulenceSpecification.class).setInflowBoundary(inlet);
      log.append("fluid: ambient turbulence source on, levels from " + inlet.getPresentationName() + "\n");
    } else if (AMBIENT.equals("freestream")) {
      if (LEN_FS <= 0.0) {
        throw new IllegalArgumentException("-Dambient=freestream needs -DlenFs");
      }
      double kAmb = 1.5 * Math.pow(TI_FS * U_REF, 2);
      double wAmb = Math.sqrt(kAmb) / (Math.pow(BETA_STAR, 0.25) * LEN_FS);
      UserFieldFunction mask = userFunction(sim, "fs_mask", String.format(
          "($${Centroid}[2] > 0) ? min(max((mag($${Velocity}) / %g - 0.97) / 0.02, 0), 1) : 0", U_REF),
          new Dimensions.Builder().build());
      UserFieldFunction sk = userFunction(sim, "ambient_k_source",
          String.format("${fs_mask} * ${Density} * %g", BETA_STAR * wAmb * kAmb),
          new Dimensions.Builder().mass(1).length(-1).time(-3).build());
      UserFieldFunction sw = userFunction(sim, "ambient_omega_source",
          String.format("${fs_mask} * ${Density} * %g", BETA2 * wAmb * wAmb),
          new Dimensions.Builder().mass(1).length(-3).time(-2).build());
      opt.setSelected(TwoEquationTurbulenceUserSourceOption.Type.SPECIFIED);
      TurbulentKineticEnergyUserSource k = fluid.getValues().get(TurbulentKineticEnergyUserSource.class);
      k.setMethod(FunctionScalarProfileMethod.class);
      k.getMethod(FunctionScalarProfileMethod.class).setFieldFunction(sk);
      SpecificDissipationRateUserSource w = fluid.getValues().get(SpecificDissipationRateUserSource.class);
      w.setMethod(FunctionScalarProfileMethod.class);
      w.getMethod(FunctionScalarProfileMethod.class).setFieldFunction(sw);
      log.append(String.format("fluid: ambient sources in the freestream only (user sources), "
          + "k_amb %.4g m2/s2, omega_amb %.4g 1/s (TI %.4f, L %.4g m, U %.2f m/s), "
          + "mask z > 0 and |U| > 0.99 U_REF%n", kAmb, wAmb, TI_FS, LEN_FS, U_REF));
    } else if (AMBIENT.equals("false")) {
      opt.setSelected(TwoEquationTurbulenceUserSourceOption.Type.NONE);
      log.append("fluid: ambient turbulence source off\n");
    } else {
      throw new IllegalArgumentException("-Dambient must be false, true or freestream, not " + AMBIENT);
    }
  }

  private UserFieldFunction userFunction(Simulation sim, String name, String def, Dimensions dims) {
    UserFieldFunction ff = (UserFieldFunction) sim.getFieldFunctionManager().hasObject(name);
    if (ff == null) {
      ff = sim.getFieldFunctionManager().createFieldFunction();
      ff.setPresentationName(name);
    }
    ff.setFunctionName(name);
    ff.setDimensions(dims);
    ff.setDefinition(def);
    return ff;
  }

  private static double prop(String key, double def) {
    return Double.parseDouble(System.getProperty(key, Double.toString(def)));
  }

  private void write(Simulation sim, String name) {
    sim.println(log.toString());
    File file = new File(new File(resolvePath(".."), sim.getPresentationName()), name);
    file.getParentFile().mkdirs();   // the run_star pre-run has no mkdir (rans_5M_..._p0dns job 39041426)
    try (PrintWriter pw = new PrintWriter(new FileWriter(file))) {
      pw.print(log.toString());
    } catch (IOException e) {
      sim.println("Could not write " + file.getPath() + ": " + e);
    }
  }
}
