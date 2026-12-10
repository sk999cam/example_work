// Solver.java -- setup doc step 9: coupled implicit solver, grid-sequencing
// initialization, k-omega under-relaxation, maximum steps.
// The Courant number is left on the expert driver's Automatic control (the
// 21.04 default), which ramps it itself; a fixed CFL would be ignored.
// Read-back goes to starccm/<sim name>/solver.txt. Saves the sim in place.
// Does not initialize or run anything.
//
// batch: starccm+ -batch macros/Solver.java -jvmargs "-DmaxSteps=5000" <case>.sim

package macro;

import java.io.*;
import star.common.*;
import star.base.neo.*;
import star.coupledflow.*;
import star.kwturb.*;

public class Solver extends StarMacro {

  static final int    GS_LEVELS  = 10;
  static final int    GS_ITERS   = 50;
  static final double GS_TOL     = 0.05;
  static final double GS_CFL     = 5.0;
  static final double KW_URF     = 0.8;

  public void execute() {
    execute0();
  }

  private void execute0() {
    Simulation sim = getActiveSimulation();
    int maxSteps = Integer.parseInt(System.getProperty("maxSteps", "5000"));
    StringBuilder log = new StringBuilder();

    CoupledImplicitSolver cis = (CoupledImplicitSolver)
        sim.getSolverManager().getSolver(CoupledImplicitSolver.class);
    cis.getExpertInitManager().getExpertInitOption()
        .setSelected(ExpertInitOption.Type.GRID_SEQ_METHOD);
    GridSequencingInit gs = (GridSequencingInit) cis.getExpertInitManager().getInit();
    gs.setMaxGSLevels(GS_LEVELS);
    gs.setMaxGSIterations(GS_ITERS);
    gs.setConvGSTol(GS_TOL);
    gs.setGSCfl(GS_CFL);
    log.append("coupled implicit: courant option " + cis.getSelectedCourantOption() + "\n");
    log.append("grid sequencing: levels " + gs.getMaxGSLevels()
        + ", iters/level " + gs.getMaxGSIterations()
        + ", tol " + gs.getConvGSTol() + ", CFL " + gs.getGSCfl() + "\n");

    KwTurbSolver kw = (KwTurbSolver) sim.getSolverManager().getSolver(KwTurbSolver.class);
    kw.getUrfQuantity().setValue(KW_URF);
    log.append("k-omega URF " + kw.getUrfQuantity().getInternalValue() + "\n");

    StepStoppingCriterion steps = (StepStoppingCriterion)
        sim.getSolverStoppingCriterionManager().getSolverStoppingCriterion("Maximum Steps");
    steps.setMaximumNumberSteps(maxSteps);
    log.append("maximum steps " + steps.getMaximumNumberSteps() + "\n");

    sim.println(log.toString());
    File file = new File(new File(resolvePath(".."), sim.getPresentationName()), "solver.txt");
    try (PrintWriter pw = new PrintWriter(new FileWriter(file))) {
      pw.print(log.toString());
    } catch (IOException e) {
      sim.println("Could not write " + file.getPath() + ": " + e);
    }

    sim.saveState(sim.getSessionDir() + File.separator
        + sim.getPresentationName() + ".sim");
  }
}
