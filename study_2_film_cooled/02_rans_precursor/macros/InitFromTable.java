// InitFromTable.java -- re-initialise the solution from an XYZ file table (the URANS perturbation
// start from a DNS field, starccm/python/dns_to_star.py) and save as a new sim.
//
// -Dtable=<csv>  columns X,Y,Z,u,v,w,T,p,k,omega,gamma (SI; p gauge, as the sim's pressure)
// The initial conditions of the physics continuum are set to the table (XYZ tabular profiles:
// velocity u v w, static temperature T, pressure p, k-omega as K_OMEGA k omega, intermittency
// gamma), the solution is cleared (fields and history) and initialised, then the initial
// conditions are put back to what they were and the table is removed, so the saved sim does not
// carry the table. The coupled solver's expert initialisation (grid sequencing) is switched off
// and left off in the saved sim: it would replace u, p, T by its own inviscid solution, and STAR
// runs it again at the start of the run. Re_theta_t has no initial-condition profile in STAR: the initialisation sets
// it itself (it is not in the table).
// -Dout=<new sim>           where to save (required; never the input sim)
// -DmaxTime=<s>             optional: Maximum Physical Time (a safety stop)
// -Dhist=<name>:<every>:<start>[,...]  optional: change solution history updates (time steps)
// -Dcheck=<dir>             optional: probe ap_probes after the initialisation (Velocity,
//                           Temperature, Pressure, cell values) -> <dir>/check_probes.csv
// Read-back: <out dir>/<sim name>/init_from_table.txt
//
// batch: starccm+ -batch macros/InitFromTable.java -jvmargs "-Dtable=... -Dout=..." <case>.sim

package macro;

import java.io.*;
import java.util.*;
import star.common.*;
import star.base.neo.*;
import star.flow.*;
import star.energy.*;
import star.turbulence.*;
import star.turbulence.transition.*;
import star.kwturb.*;
import star.post.*;
import star.coupledflow.*;

public class InitFromTable extends StarMacro {

  private Simulation sim;
  private final StringBuilder log = new StringBuilder();

  public void execute() {
    sim = getActiveSimulation();
    String table = System.getProperty("table");
    String out = System.getProperty("out");
    if (table == null || out == null) {
      throw new IllegalStateException("-Dtable=<csv> and -Dout=<new sim> are required");
    }
    File outFile = new File(out).getAbsoluteFile();
    if (outFile.getName().equals(sim.getPresentationName() + ".sim")
        && outFile.getParentFile().equals(new File(sim.getSessionDir()).getAbsoluteFile())) {
      throw new IllegalStateException("-Dout must not be the input sim");
    }
    log.append("input sim " + sim.getSessionDir() + "/" + sim.getPresentationName() + ".sim, time "
        + sim.getSolution().getPhysicalTime() + " s, iteration "
        + sim.getSimulationIterator().getCurrentIteration() + "\n");

    FileTable t = (FileTable) sim.getTableManager().createFromFile(table);
    t.setPresentationName("init_table");
    log.append("table " + table + "\n");

    PhysicsContinuum pc = null;
    for (Object o : sim.getContinuumManager().getObjects()) {
      if (o instanceof PhysicsContinuum) {
        pc = (PhysicsContinuum) o;
      }
    }
    ContinuumConditionManager ic = pc.getInitialConditions();
    KwTurbSpecOption spec = ic.get(KwTurbSpecOption.class);
    KwTurbSpecOption.Type specWas = spec.getSelectedElement();
    spec.setSelected(KwTurbSpecOption.Type.K_OMEGA);   // the k and omega profiles exist only then
    VelocityProfile vp = ic.get(VelocityProfile.class);
    Profile[] scalars = {ic.get(StaticTemperatureProfile.class), ic.get(InitialPressureProfile.class),
        ic.get(TurbulentKineticEnergyProfile.class), ic.get(SpecificDissipationRateProfile.class),
        ic.get(IntermittencyProfile.class)};
    String[] cols = {"T", "p", "k", "omega", "gamma"};

    vp.setMethod(XyzTabularVectorProfileMethod.class);
    XyzTabularVectorProfileMethod vm = (XyzTabularVectorProfileMethod) vp.getMethod();
    vm.setTable(t);
    vm.setXData("u");
    vm.setYData("v");
    vm.setZData("w");
    for (int i = 0; i < scalars.length; i++) {
      scalars[i].setMethod(XyzTabularScalarProfileMethod.class);
      XyzTabularScalarProfileMethod m = (XyzTabularScalarProfileMethod) scalars[i].getMethod();
      m.setTable(t);
      m.setData(cols[i]);
      log.append(String.format("IC %-34s <- table column %s%n", scalars[i].getPresentationName(), cols[i]));
    }

    // the coupled solver's expert initialisation (grid sequencing, Solver.java) would replace
    // u, p and T by its own inviscid solution: off for this initialisation, then back
    CoupledImplicitSolver cis = (CoupledImplicitSolver)
        sim.getSolverManager().getSolver(CoupledImplicitSolver.class);
    ExpertInitOption ei = cis.getExpertInitManager().getExpertInitOption();
    ExpertInitOption.Type eiWas = ei.getSelectedElement();
    ei.setSelected(ExpertInitOption.Type.NO_METHOD);
    sim.getSolution().clearSolution(Solution.Clear.History, Solution.Clear.Fields);
    sim.getSolution().initializeSolution();
    // left off: STAR runs the expert initialisation again at the start of the run (tested on the
    // 5M: with grid sequencing back on, 3 steps moved u by 11 m/s median, the table field was lost)
    log.append("coupled solver expert initialisation: NO_METHOD (was " + eiWas + "), left off\n");
    log.append("cleared (fields, history) and initialised: time " + sim.getSolution().getPhysicalTime()
        + " s, iteration " + sim.getSimulationIterator().getCurrentIteration() + "\n");

    String check = System.getProperty("check");
    if (check != null) {
      Part ap = (Part) sim.getPartManager().getObject("ap_probes");
      XyzInternalTable ct = sim.getTableManager().createTable(XyzInternalTable.class);
      ct.setPresentationName("check_probes");
      ct.getParts().setObjects(ap);
      PrimitiveFieldFunction vel = (PrimitiveFieldFunction) function("Velocity");
      ct.setFieldFunctions(new ArrayList<FieldFunction>(Arrays.asList(vel.getComponentFunction(0),
          vel.getComponentFunction(1), vel.getComponentFunction(2), function("Temperature"),
          function("Pressure"), function("Turbulent Kinetic Energy"), function("Intermittency"))));
      ct.setExtractVertexData(false);
      ct.extract();
      new File(check).mkdirs();
      ct.export(new File(check, "check_probes.csv").getPath(), ",");
      sim.getTableManager().deleteChildren(Arrays.asList((Table) ct));
      log.append("check -> " + new File(check, "check_probes.csv") + "\n");
    }

    // back to constant initial conditions (the values the RANS set-up had), so the table can go
    vp.setMethod(ConstantVectorProfileMethod.class);
    for (Profile p : scalars) {
      p.setMethod(ConstantScalarProfileMethod.class);
    }
    spec.setSelected(specWas);
    sim.getTableManager().deleteChildren(Arrays.asList((Table) t));
    log.append("initial conditions back to constant, k-omega spec " + specWas + "; table removed\n");

    if (System.getProperty("maxTime") != null) {
      PhysicalTimeStoppingCriterion st = (PhysicalTimeStoppingCriterion)
          sim.getSolverStoppingCriterionManager().getSolverStoppingCriterion("Maximum Physical Time");
      st.getMaximumTime().setValue(Double.parseDouble(System.getProperty("maxTime")));
      log.append("Maximum Physical Time " + st.getMaximumTime().getInternalValue() + " s\n");
    }
    if (System.getProperty("hist") != null) {
      SolutionHistoryManager shm = sim.get(SolutionHistoryManager.class);
      for (String spec3 : System.getProperty("hist").split(",")) {
        String[] f = spec3.split(":");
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

    outFile.getParentFile().mkdirs();
    sim.saveState(outFile.getPath());
    log.append("saved " + outFile + "\n");
    sim.println(log.toString());
    String name = outFile.getName().replaceAll("\\.sim$", "");
    File rb = new File(new File(outFile.getParentFile(), name), "init_from_table.txt");
    rb.getParentFile().mkdirs();
    try (PrintWriter pw = new PrintWriter(new FileWriter(rb))) {
      pw.print(log.toString());
    } catch (IOException e) {
      sim.println("Could not write " + rb + ": " + e);
    }
  }

  private FieldFunction function(String name) {
    for (FieldFunction f : sim.getFieldFunctionManager().getObjects()) {
      if (f.getPresentationName().equals(name)) {
        return f;
      }
    }
    throw new IllegalStateException("field function not found: " + name);
  }
}
