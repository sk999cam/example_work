// RunControl.java -- run control of an unsteady sim for wall-clock-limited batch jobs.
//
//  - Stop File: used, and a simulation criterion, not an inner-iteration one. As an inner
//    criterion (the state the URANS sims had) ABORT only ends the inner loop of every time
//    step and the run goes on to the Slurm limit without saving (urans_50M job 38527298:
//    1771 steps lost, the last 446 with 1 inner iteration each).
//  - Autosave every -DsaveEvery time steps (default 200, ~1.7 h on the 50M URANS at 5
//    nodes), keeping the -DsaveKeep newest (default 2) as <case>@<n>.sim; a job killed
//    by Slurm then restarts from the last autosave (run_star.slurm.template). The
//    end-of-batch autosave stays on.
//  - -Dcfl=<c> (optional): constant CFL of the coupled implicit solver (Unsteady.java sets 50;
//    on the 50M mesh the inner iterations stopped converging from time step ~4 at 50, job 1).
// Read-back appended to starccm/<sim name>/run_control.txt. Saves the sim in place.
//
// batch: starccm+ -batch macros/RunControl.java <case>.sim   (-DsaveEvery=200 -DsaveKeep=2 -Dcfl=10)

package macro;

import java.io.*;
import star.common.*;
import star.coupledflow.*;

public class RunControl extends StarMacro {

  public void execute() {
    Simulation sim = getActiveSimulation();
    int every = Integer.parseInt(System.getProperty("saveEvery", "200"));
    int keep = Integer.parseInt(System.getProperty("saveKeep", "2"));
    StringBuilder log = new StringBuilder();

    for (SolverStoppingCriterion c : sim.getSolverStoppingCriterionManager().getObjects()) {
      if (c instanceof AbortFileStoppingCriterion) {
        AbortFileStoppingCriterion a = (AbortFileStoppingCriterion) c;
        log.append("Stop File before: used " + a.getIsUsed() + ", inner iteration criterion "
            + a.isInnerIterationCriterion() + ", file " + a.getFilePath() + "\n");
        a.setIsUsed(true);
        a.setInnerIterationCriterion(false);
        log.append("Stop File now:    used " + a.getIsUsed() + ", inner iteration criterion "
            + a.isInnerIterationCriterion() + ", file " + a.getFilePath() + "\n");
      }
    }

    CoupledImplicitSolver cis = (CoupledImplicitSolver)
        sim.getSolverManager().getSolver(CoupledImplicitSolver.class);
    if (System.getProperty("cfl") != null) {
      EnumeratedOption opt = cis.getSelectedCourantOption().getEnumeratedOption();
      cis.setSelectedCourantOption(new EnumeratedOptionInput(opt, CourantNumberControlOption.Type.CONSTANT_CFL));
      cis.setCFL(Double.parseDouble(System.getProperty("cfl")));
    }
    log.append("coupled implicit: courant option " + cis.getSelectedCourantOption()
        + ", CFL " + cis.getCFL() + "\n");

    AutoSave as = sim.getSimulationIterator().getAutoSave();
    as.setAutoSaveBatch(true);
    as.setAutoSaveMesh(false);
    as.setMaxAutosavedFiles(keep);
    StarUpdate su = as.getStarUpdate();
    su.setEnabled(every > 0);
    if (every > 0) {
      su.getUpdateModeOption().setSelected(StarUpdateModeOption.Type.TIMESTEP);
      su.getTimeStepUpdateFrequency().setTimeSteps(every);
    }
    log.append("autosave: batch end " + as.getAutoSaveBatch() + ", every " + (every > 0 ? every
        + " time steps" : "off") + ", keep " + as.getMaxAutosavedFiles() + ", mode "
        + su.getUpdateModeOption().getSelectedElement() + "\n");

    sim.println(log.toString());
    String name = sim.getPresentationName();
    File dir = new File(sim.getSessionDir(), name);
    dir.mkdirs();
    try (PrintWriter w = new PrintWriter(new FileWriter(new File(dir, "run_control.txt"), true))) {
      w.print(log);
    } catch (IOException e) {
      sim.println("RunControl: " + e);
    }
    sim.saveState(sim.getSessionDir() + File.separator + name + ".sim");
  }
}
