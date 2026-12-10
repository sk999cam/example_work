// ExportHistory.java -- write the recorded states of the URANS solution histories as CSV.
//
// For every solution history (or only -Dhist=<name>[,<name>...]): a recorded solution view steps
// through the states (every -Devery-th, from -Dfirst to -Dlast state index; default all), and an
// XYZ table over the history's inputs (the DNS-point probes of DnsOutputs.java, or plate_wall)
// with the history's fields is extracted for each state and written to
//   <out>/<hist>/<hist>_ts<time step>.csv     (columns: fields, vectors as components, then
//                                             X Y Z; cell values)
// <out> is -Dout (default "history_csv" next to the sim). Each history file is rescanned first,
// so any copy of the sim exports every state in the file.
// -Dpart=<dir> (e.g. history/part_01): export the archived history files <dir>/<hist>.simh
// instead (run_star.slurm.template moves each finished job's files there), to
// <out>/<dir name>/<hist>/. A list of the states written (index, time step, physical time) goes
// to states.txt in each output folder. The sim is not saved, so the archived files are only read.
// The first state of every job repeats the last of the job before (STAR records all histories
// at a restart): drop repeated time steps when joining parts.
//
// batch: starccm+ -batch macros/ExportHistory.java <case>.sim   (-Dhist=hist_probes -Devery=1)

package macro;

import java.io.*;
import java.util.*;
import star.common.*;
import star.base.neo.*;
import star.post.*;

public class ExportHistory extends StarMacro {

  public void execute() {
    try {
      execute0();
    } catch (RuntimeException e) {
      StringWriter sw = new StringWriter();
      e.printStackTrace(new PrintWriter(sw));
      getActiveSimulation().println("ExportHistory failed: " + sw);
      throw e;
    }
  }

  private void execute0() {
    Simulation sim = getActiveSimulation();
    String out = System.getProperty("out", "history_csv");
    if (!new File(out).isAbsolute()) {
      out = new File(sim.getSessionDir(), out).getPath();
    }
    Set<String> only = new HashSet<String>();
    if (System.getProperty("hist") != null) {
      only.addAll(Arrays.asList(System.getProperty("hist").split(",")));
    }
    int every = Integer.parseInt(System.getProperty("every", "1"));
    int first = Integer.parseInt(System.getProperty("first", "-1"));
    int last = Integer.parseInt(System.getProperty("last", "-1"));

    String part = System.getProperty("part");

    SolutionHistoryManager shm = sim.get(SolutionHistoryManager.class);
    for (SolutionHistory h : new ArrayList<SolutionHistory>(shm.getObjects())) {
      String name = h.getPresentationName();
      if (!only.isEmpty() && !only.contains(name)) {
        continue;
      }
      SolutionHistory src = h;
      File dir = new File(out, name);
      if (part != null) {
        // an archived part (history/part_NN/<name>.simh, closed by a finished job): opened as
        // a new history, read only; points and fields are those of the sim's history <name>
        File pd = new File(part).isAbsolute() ? new File(part) : new File(sim.getSessionDir(), part);
        File f = new File(pd, name + ".simh");
        if (!f.isFile()) {
          continue;
        }
        // (true, true) as STAR's "Load Solution History" action; (false, false) creates a new,
        // empty file over it
        src = shm.createForFile(f.getPath(), true, true);
        src.setAutoRecord(false);
        dir = new File(new File(out, pd.getName()), name);
      }
      // the states are read from the .simh file: a sim saved before (some of) them were
      // recorded, e.g. the set-up sim of a killed job, lists only what it knew at saving
      src.rescanFile();
      int n = src.getNumberOfStates();
      sim.println("ExportHistory: " + name + " " + src.getPath() + ": " + n + " states, index "
          + src.getMinStateIndex() + ".." + src.getMaxStateIndex());
      if (n == 0) {
        continue;
      }
      dir.mkdirs();
      RecordedSolutionView view = src.createRecordedSolutionView();
      XyzInternalTable t = sim.getTableManager().createTable(XyzInternalTable.class);
      t.setPresentationName("export_" + name);
      t.setObjects(new ArrayList<NamedObject>(h.getInputs().getObjects()));
      // vectors as components (a vector field function exports as its magnitude)
      List<FieldFunction> ffs = new ArrayList<FieldFunction>();
      List<FieldFunction> all = new ArrayList<FieldFunction>(h.getFunctions());
      // SolutionHistory.getVectors() throws ConcurrentModificationException (21.04): name them
      Set<String> vec = new HashSet<String>(Arrays.asList("Velocity", "Wall Shear Stress"));
      for (FieldFunction f : all) {
        if (vec.contains(f.getPresentationName())) {
          for (int c = 0; c < 3; c++) {
            ffs.add(f.getComponentFunction(c));
          }
        } else {
          ffs.add(f);
        }
      }
      t.setFieldFunctions(ffs);
      t.setExtractVertexData(false);
      t.setRepresentation(view.getRepresentation());
      int i0 = first < 0 ? src.getMinStateIndex() : first;
      int i1 = last < 0 ? src.getMaxStateIndex() : last;
      try (PrintWriter states = new PrintWriter(new FileWriter(new File(dir, "states.txt")))) {
        states.println("# state_index time_step physical_time_s file");
        for (int i = i0; i <= i1; i += every) {
          view.setStateIndex(i);
          int ts = view.getTimeStep();
          String f = String.format("%s_ts%06d.csv", name, ts);
          t.extract();
          t.export(new File(dir, f).getPath(), ",");
          states.println(i + " " + ts + " " + view.getPhysicalTime() + " " + f);
        }
      } catch (IOException e) {
        sim.println("ExportHistory: " + e);
      }
      sim.println("ExportHistory: wrote " + dir);
    }
  }
}
