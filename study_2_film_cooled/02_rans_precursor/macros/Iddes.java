// Iddes.java -- switch an unsteady SST k-omega sim (URANS) to SST k-omega IDDES (hybrid RANS-LES).
//
//  - turbulence: RANS -> Detached Eddy Simulation, SST k-omega -> SST k-omega Detached Eddy,
//    formulation IDDES (STAR default coefficients); all-y+ wall treatment kept
//  - gamma-Re_theta transition: off (-Dgamma=true tries to keep it; whether STAR allows it is
//    written to the read-back)
//  - convection: Hybrid DES/BCD (bounded central in the LES region, 2nd-order upwind in RANS);
//    -Dconv=<FlowUpwindOption.Type> overrides it, also with -DtimeOnly=true (50M job 2: BOUNDED_CENTRAL,
//    because the hybrid blending sigma was ~0.66 upwind in the 50M freestream, job 1);
//    -Dbcd=<0..1> sets the bounded-central upwind factor; the factor is always logged
//  - ambient turbulence sources in "fluid": off (the resolved freestream turbulence decays on its
//    own, as in the DNS; a held modelled k would put RANS-level nu_t back into the freestream)
//  - synthetic turbulence (SEM, Intensity + Length Scale) at "inlet" and "reservoir_inlet": the
//    boundaries' existing TI / length-scale values (freestream 5.5 %, 3.2 mm, 0.1 % in the inlet
//    BL; coolant 15 %, 1.2 mm) become the synthetic-eddy targets. -Dsem=false leaves it off.
//  - time: -Ddt (default 2e-7 s), 2nd order; -DinnerIters (default 5); -Dcfl (coupled implicit,
//    default 10); stop at -DtMax (default 28.8 ms), or -Dsteps=<n> time steps from now (tests)
//  - -Dhist=<name>:<every>:<start>[,...]  solution history updates (time steps), as InitFromTable
//  - -DmeanStart=<n>: the field mean monitors (mean_*, Unsteady.java) start at time step n;
//    -DmeanEvery=<n>: they update every n time steps (each changed only when given);
//    -DresetMeans=true: re-create them empty (every -DmeanEvery, default 10, from -DmeanStart)
//  - -Dp0cool=<Pa gauge>: total pressure of "reservoir_inlet" (the coolant plenum); also with -DtimeOnly=true
//    (50M job 2: the DNS plenum p0_cool 81 110 Pa abs = 4513.8 Pa gauge, was 4040)
//  - -DtimeOnly=true: only the time step, inner iterations and stopping (an IDDES sim already)
//  - -DinletTvr=<r>: at "inlet" and "reservoir_inlet", the modelled k-omega becomes Intensity +
//    Viscosity Ratio with nu_t/nu = r (SGS level, e.g. 1), so the inlets no longer inject RANS-level
//    nu_t with the synthetic eddies; the TI (and length-scale) profiles stay the SEM targets. Also
//    with -DtimeOnly=true//  - the inlet boundaries' conditions and values after the switch go to the read-back
//    (what STAR offers for SEM)
// Read-back: starccm/<sim name>/iddes.txt. Saves to -Dout (default: in place).
//
// batch: starccm+ -batch macros/Iddes.java -jvmargs "-Dout=<new.sim>" <urans>.sim

package macro;

import java.io.*;
import java.util.*;
import star.common.*;
import star.base.neo.*;
import star.base.report.*;
import star.flow.*;
import star.coupledflow.*;
import star.turbulence.*;
import star.turbulence.synturb.*;
import star.kwturb.*;
import star.post.*;

public class Iddes extends StarMacro {

  private Simulation sim;
  private final StringBuilder log = new StringBuilder();

  public void execute() {
    sim = getActiveSimulation();
    PhysicsContinuum pc = (PhysicsContinuum) sim.getContinuumManager().getContinuum("Physics 1");
    if (pc.getModelManager().hasModel(ImplicitUnsteadyModel.class) == null) {
      throw new IllegalStateException("the sim is not implicit unsteady: run Unsteady.java first");
    }

    boolean timeOnly = Boolean.parseBoolean(System.getProperty("timeOnly", "false"));
    if (!timeOnly) {
      setModels(pc);
    } else {
      log.append("timeOnly: models, convection, sources and SEM unchanged\n");
    }
    if (timeOnly && System.getProperty("conv") != null) {
      setConvection(pc, null);
    }
    if (System.getProperty("inletTvr") != null) {
      setInletTvr(Double.parseDouble(System.getProperty("inletTvr")));
    }
    if (System.getProperty("p0cool") != null) {
      setP0Cool(Double.parseDouble(System.getProperty("p0cool")));
    }
    setTime();
    setHist();
    setMeanStart();
    finish(pc);
  }

  private void setModels(PhysicsContinuum pc) {
    // ---- turbulence model: SST RANS -> SST IDDES
    Model grt = pc.getModelManager().hasModel(GammaReThetaTransitionModel.class);
    if (grt != null) {
      pc.disableModel(grt);
    }
    for (Class<? extends Model> c : Arrays.asList(KwAllYplusWallTreatment.class, SstKwTurbModel.class,
        KOmegaTurbulence.class, RansTurbulenceModel.class)) {
      Model m = pc.getModelManager().hasModel(c);
      if (m != null && !(m instanceof SstKwTurbDesModel)) {
        pc.disableModel(m);
      }
    }
    pc.enable(DesTurbulenceModel.class);
    pc.enable(SstKwTurbDesModel.class);   // provides k-omega itself
    pc.enable(KwAllYplusWallTreatment.class);
    SstKwTurbDesModel des = pc.getModelManager().getModel(SstKwTurbDesModel.class);
    des.getDesFormulationOption().setSelected(DesFormulationOption.Type.IDDES);
    IddesCoefficients ic = des.getIddesCoefficients();
    log.append(String.format("SST k-omega DES: formulation %s, CDES kw %.3f ke %.3f; IDDES Ct %.3f Cl %.3f Cdt %.3f%n",
        des.getDesFormulationOption().getSelectedElement(), des.getCdesKw(), des.getCdesKe(),
        ic.getCt(), ic.getCl(), ic.getCdt()));
    if (Boolean.parseBoolean(System.getProperty("gamma", "false"))) {
      try {
        pc.enable(GammaReThetaTransitionModel.class);
        log.append("gamma-Re_theta: re-enabled with DES (STAR allows it)\n");
      } catch (Exception e) {
        log.append("gamma-Re_theta: STAR does not allow it with DES: " + e.getMessage() + "\n");
      }
    } else {
      log.append("gamma-Re_theta: off\n");
    }

    // ---- convection: hybrid DES / bounded central (setConvection: -Dconv / -Dbcd)
    setConvection(pc, "DES_HYBRID_BCD");

    // ---- ambient sources off
    Region fluid = sim.getRegionManager().getRegion("fluid");
    TwoEquationTurbulenceUserSourceOption amb =
        fluid.getConditions().get(TwoEquationTurbulenceUserSourceOption.class);
    log.append("fluid: turbulence user/ambient sources " + amb.getSelectedElement() + " -> NONE\n");
    amb.setSelected(TwoEquationTurbulenceUserSourceOption.Type.NONE);

    // ---- synthetic turbulence at the inlets
    boolean sem = Boolean.parseBoolean(System.getProperty("sem", "true"));
    for (String bn : new String[] {"inlet", "reservoir_inlet"}) {
      Boundary b = fluid.getBoundaryManager().getBoundary(bn);
      PseudoTurbulenceSpecOption ps = b.getConditions().get(PseudoTurbulenceSpecOption.class);
      ps.setSelected(sem ? PseudoTurbulenceSpecOption.Type.INTENSITY_LENGTH_SCALE
                         : PseudoTurbulenceSpecOption.Type.NONE);
      log.append(bn + ": synthetic turbulence " + ps.getSelectedElement() + "\n");
      for (Object o : b.getConditions().getObjects()) {
        log.append("  condition " + ((ClientServerObject) o).getPresentationName() + " ["
            + o.getClass().getSimpleName() + "]" + (o instanceof EnumeratedOption
            ? " = " + ((EnumeratedOption<?>) o).getSelectedElement() : "") + "\n");
      }
      for (Object o : b.getValues().getObjects()) {
        String v = "";
        if (o instanceof ScalarProfile) {
          Object m = ((ScalarProfile) o).getMethod();
          v = " method " + m.getClass().getSimpleName();
          if (m instanceof ConstantScalarProfileMethod) {
            ScalarPhysicalQuantity q = ((ConstantScalarProfileMethod) m).getQuantity();
            v += " = " + q.getInternalValue() + " " + q.getUnits().getPresentationName();
          }
        } else if (o instanceof ScalarPhysicalQuantity) {
          v = " = " + ((ScalarPhysicalQuantity) o).getInternalValue();
        }
        log.append("  value " + ((ClientServerObject) o).getPresentationName() + " ["
            + o.getClass().getSimpleName() + "]" + v + "\n");
      }
    }

  }

  private void setInletTvr(double tvr) {
    Region fluid = sim.getRegionManager().getRegion("fluid");
    for (String bn : new String[] {"inlet", "reservoir_inlet"}) {
      Boundary b = fluid.getBoundaryManager().getBoundary(bn);
      KwTurbSpecOption spec = b.getConditions().get(KwTurbSpecOption.class);
      log.append(bn + ": modelled k-omega " + spec.getSelectedElement());
      spec.setSelected(KwTurbSpecOption.Type.INTENSITY_VISCOSITY_RATIO);
      TurbulentViscosityRatioProfile p = b.getValues().get(TurbulentViscosityRatioProfile.class);
      p.setMethod(ConstantScalarProfileMethod.class);
      ((ConstantScalarProfileMethod) p.getMethod()).getQuantity().setValue(tvr);
      log.append(" -> " + spec.getSelectedElement() + ", nu_t/nu "
          + ((ConstantScalarProfileMethod) p.getMethod()).getQuantity().getInternalValue()
          + "; synthetic turbulence " + b.getConditions().get(PseudoTurbulenceSpecOption.class).getSelectedElement()
          + "\n");
      for (Object o : b.getValues().getObjects()) {
        if (o instanceof ScalarProfile) {
          Object m = ((ScalarProfile) o).getMethod();
          String v = m.getClass().getSimpleName();
          if (m instanceof ConstantScalarProfileMethod) {
            v += " = " + ((ConstantScalarProfileMethod) m).getQuantity().getInternalValue();
          }
          log.append("  value " + ((ClientServerObject) o).getPresentationName() + " " + v + "\n");
        }
      }
    }
  }

  private void setTime() {
    // ---- time step, inner iterations, stopping
    ImplicitUnsteadySolver ius = (ImplicitUnsteadySolver)
        sim.getSolverManager().getSolver(ImplicitUnsteadySolver.class);
    ius.setTimeStep(dbl("dt", 2.0e-7));
    ius.getTimeDiscretizationOption().setSelected(TimeDiscretizationOption.Type.SECOND_ORDER);
    CoupledImplicitSolver cis = (CoupledImplicitSolver)
        sim.getSolverManager().getSolver(CoupledImplicitSolver.class);
    cis.setCFL(dbl("cfl", 10.0));
    log.append("time step " + ius.getTimeStep().getInternalValue() + " s, "
        + ius.getTimeDiscretizationOption().getSelectedElement() + "; coupled CFL " + cis.getCFL() + "\n");
    int inner = Integer.parseInt(System.getProperty("innerIters", "5"));
    double tStop = dbl("tMax", 0.0288);
    if (System.getProperty("steps") != null) {   // n more time steps from the current time
      tStop = sim.getSolution().getPhysicalTime()
          + (Integer.parseInt(System.getProperty("steps")) - 0.5) * ius.getTimeStep().getInternalValue();
    }
    for (SolverStoppingCriterion c : sim.getSolverStoppingCriterionManager().getObjects()) {
      if (c instanceof InnerIterationStoppingCriterion) {
        ((InnerIterationStoppingCriterion) c).setMaximumNumberInnerIterations(inner);
        c.setIsUsed(true);
      } else if (c instanceof StepStoppingCriterion) {
        c.setIsUsed(false);
      } else if (c instanceof PhysicalTimeStoppingCriterion) {
        ((PhysicalTimeStoppingCriterion) c).getMaximumTime().setValue(tStop);
        c.setIsUsed(true);
      }
    }
    for (SolverStoppingCriterion c : sim.getSolverStoppingCriterionManager().getObjects()) {
      String v = "";
      if (c instanceof InnerIterationStoppingCriterion) {
        v = " " + ((InnerIterationStoppingCriterion) c).getMaximumNumberInnerIterations();
      } else if (c instanceof StepStoppingCriterion) {
        v = " " + ((StepStoppingCriterion) c).getMaximumNumberSteps();
      } else if (c instanceof PhysicalTimeStoppingCriterion) {
        v = " " + ((PhysicalTimeStoppingCriterion) c).getMaximumTime().getInternalValue() + " s";
      }
      log.append(String.format("  %-28s used %-5s%s%n", c.getPresentationName(), c.getIsUsed(), v));
    }

  }

  private void setHist() {
    if (System.getProperty("hist") == null) {
      return;
    }
    SolutionHistoryManager shm = sim.get(SolutionHistoryManager.class);
    for (String spec : System.getProperty("hist").split(",")) {
      String[] f = spec.split(":");
      for (SolutionHistory h : shm.getObjects()) {
        if (h.getPresentationName().equals(f[0])) {
          StarUpdate u = h.getUpdate();
          u.getTimeStepUpdateFrequency().setTimeSteps(Integer.parseInt(f[1]));
          u.getTimeStepUpdateFrequency().setStart(Integer.parseInt(f[2]));
          log.append(String.format("%s: every %d time steps from %d%n", f[0],
              u.getTimeStepUpdateFrequency().getTimeSteps(), u.getTimeStepUpdateFrequency().getStart()));
        }
      }
    }
  }

  // -DresetMeans=true: empty every mean_* field mean monitor in place and set it to update every -DmeanEvery steps
  // (default 10) from -DmeanStart, so the averages restart with one uniform sampling interval (STAR averages per
  // sample, so mixed intervals weight time unevenly: 50M IDDES jobs 3-4). The monitors cannot be deleted (their
  // field functions are referenced); switching the field function away and back clears the samples (5M test
  // 2026-11-09: count 2918 -> 0; disabling, sliding window and parts changes do not clear them).
  private void resetMeans() {
    int every = Integer.parseInt(System.getProperty("meanEvery", "10"));
    int start = Integer.parseInt(System.getProperty("meanStart"));
    FieldFunction other = null;
    for (FieldFunction f : sim.getFieldFunctionManager().getObjects()) {
      if (f.getPresentationName().equals("Volume")) {
        other = f;
      }
    }
    int n = 0, left = 0;
    for (Monitor m : sim.getMonitorManager().getObjects()) {
      if (m instanceof FieldMeanMonitor && m.getPresentationName().startsWith("mean_")) {
        FieldMeanMonitor f = (FieldMeanMonitor) m;
        FieldFunction ff = f.getFieldFunction();
        f.setFieldFunction(other);
        f.setFieldFunction(ff);
        StarUpdate u = f.getStarUpdate();
        u.getUpdateModeOption().setSelected(StarUpdateModeOption.Type.TIMESTEP);
        u.getTimeStepUpdateFrequency().setTimeSteps(every);
        u.getTimeStepUpdateFrequency().setStart(start);
        left += f.getSampleCount();
        n++;
      }
    }
    if (left != 0) {
      throw new IllegalStateException("mean monitors not emptied: " + left + " samples left");
    }
    log.append(String.format("%d field mean monitors emptied (0 samples): every %d time steps from %d%n", n, every, start));
  }

  private void setConvection(PhysicsContinuum pc, String def) {
    CoupledFlowModel cfm = pc.getModelManager().getModel(CoupledFlowModel.class);
    String was = cfm.getUpwindOption().getSelectedElement().toString();
    String want = System.getProperty("conv", def);
    if (want != null) {
      cfm.getUpwindOption().setSelected(FlowUpwindOption.Type.valueOf(want));
    }
    log.append("convection: " + was + " -> " + cfm.getUpwindOption().getSelectedElement() + "\n");
    BoundedCentralParameters bc = cfm.getBoundedCentralParameters();
    if (bc != null) {
      double f0 = bc.getFactor();
      if (System.getProperty("bcd") != null) {
        bc.setFactor(Double.parseDouble(System.getProperty("bcd")));
      }
      log.append(String.format("  bounded-central upwind factor %.4f -> %.4f%n", f0, bc.getFactor()));
    } else {
      log.append("  no bounded-central parameters on this scheme\n");
    }
  }

  private void setP0Cool(double p0) {
    Boundary b = sim.getRegionManager().getRegion("fluid").getBoundaryManager().getBoundary("reservoir_inlet");
    TotalPressureProfile tp = b.getValues().get(TotalPressureProfile.class);
    ScalarPhysicalQuantity q = ((ConstantScalarProfileMethod) tp.getMethod()).getQuantity();
    double was = q.getInternalValue();
    q.setValue(p0);
    log.append(String.format("reservoir_inlet total pressure %.1f -> %.1f Pa gauge%n", was, q.getInternalValue()));
  }

  private void setMeanStart() {
    // -DmeanStart sets the start step, -DmeanEvery the update interval (time steps); each is changed only when given,
    // so a running average keeps its start (50M job 4: -DmeanEvery=10 only, as the DNS nstat 10)
    if (Boolean.parseBoolean(System.getProperty("resetMeans", "false"))) {
      resetMeans();
      return;
    }
    if (System.getProperty("meanStart") == null && System.getProperty("meanEvery") == null) {
      return;
    }
    int n = 0;
    String desc = "";
    for (Monitor m : sim.getMonitorManager().getObjects()) {
      if (m instanceof FieldMeanMonitor && m.getPresentationName().startsWith("mean_")) {
        StarUpdate u = ((FieldMeanMonitor) m).getStarUpdate();
        int e0 = u.getTimeStepUpdateFrequency().getTimeSteps(), s0 = u.getTimeStepUpdateFrequency().getStart();
        if (System.getProperty("meanEvery") != null) {
          u.getTimeStepUpdateFrequency().setTimeSteps(Integer.parseInt(System.getProperty("meanEvery")));
        }
        if (System.getProperty("meanStart") != null) {
          u.getTimeStepUpdateFrequency().setStart(Integer.parseInt(System.getProperty("meanStart")));
        }
        desc = String.format("every %d -> %d time steps, start %d -> %d", e0,
            u.getTimeStepUpdateFrequency().getTimeSteps(), s0, u.getTimeStepUpdateFrequency().getStart());
        n++;
      }
    }
    log.append(String.format("%d field mean monitors: %s%n", n, desc));
  }

  private void finish(PhysicsContinuum pc) {
    StringBuilder ml = new StringBuilder("continuum models:\n");
    for (Model m : pc.getModelManager().getObjects()) {
      ml.append("  " + m.getPresentationName() + "\n");
    }
    log.insert(0, ml);

    String out = System.getProperty("out",
        sim.getSessionDir() + File.separator + sim.getPresentationName() + ".sim");
    sim.saveState(out);
    log.append("saved " + out + "\n");
    sim.println(log.toString());
    String name = new File(out).getName().replaceAll("\\.sim$", "");
    File rb = new File(new File(resolvePath(".."), name), "iddes.txt");
    rb.getParentFile().mkdirs();
    try (PrintWriter pw = new PrintWriter(new FileWriter(rb))) {
      pw.print(log.toString());
    } catch (IOException e) {
      sim.println("Could not write " + rb + ": " + e);
    }
  }

  private static double dbl(String key, double def) {
    String v = System.getProperty(key);
    return v == null ? def : Double.parseDouble(v);
  }
}
