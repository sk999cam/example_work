// MapSolution.java -- interpolate the solution of the open sim onto another
// mesh of the same topology (e.g. rans_50M -> rans_100M) with STAR's
// Replace Mesh, and save the result under a new name. The open (source) sim
// file is not overwritten.
//
//  1. delete the periodic interface (it refers to the old boundaries and adds
//     interface boundaries; Periodic.java re-creates it on the new ones)
//  2. import the target CGNS (one region per block)
//  3. combine the new block regions into one region, fusing the point-matched
//     block faces (as JoinAndGroup.java), and group its patches into the 8
//     families of patch_families.csv, so its boundaries match "fluid"
//  4. Replace Mesh: fluid -> new region. The solution is interpolated with the
//     higher-order stencil (distance-weighted least squares) unless
//     -DhigherOrder=false (nearest neighbour). Physics and boundary
//     conditions are copied over and the old region is deleted.
//  5. rename the new region "fluid", save as -Dout
//
// Follow with Periodic, Boundaries, Reports, MeshCheck, Inspect
// (macros/map_solution.sh does the whole chain).
//
// batch: starccm+ -batch macros/MapSolution.java \
//          -jvmargs "-Dmesh=<target>.cgns -Dout=<dir>/<new case>.sim" <source>.sim

package macro;

import java.io.*;
import java.util.*;
import star.common.*;
import star.base.neo.*;

public class MapSolution extends StarMacro {

  static final double FUSE_TOL = 1.0e-7;   // m, as JoinAndGroup.java

  public void execute() {
    execute0();
  }

  private void execute0() {
    Simulation sim = getActiveSimulation();
    String mesh = System.getProperty("mesh");
    String out = System.getProperty("out");
    boolean higherOrder = !"false".equals(System.getProperty("higherOrder"));
    if (mesh == null || out == null) {
      throw new IllegalArgumentException("need -Dmesh=<target>.cgns and -Dout=<new>.sim");
    }
    MeshManager mm = sim.getMeshManager();
    Region fluid = sim.getRegionManager().getRegion("fluid");
    sim.println("MAP source " + sim.getPresentationName() + ": iteration "
        + sim.getSimulationIterator().getCurrentIteration() + ", "
        + cells(sim, fluid) + " cells");

    // ---- 1. periodic interface off the old boundaries (it also adds its own
    //         interface boundaries to "fluid", which the target has not got)
    InterfaceManager im = sim.getInterfaceManager();
    for (Interface i : new ArrayList<Interface>(im.getObjects())) {
      sim.println("MAP deleting interface " + i.getPresentationName());
      im.deleteInterfaces(i);
    }

    // ---- 2. import
    Set<Region> before = new HashSet<Region>(sim.getRegionManager().getRegions());
    sim.println("MAP importing " + mesh);
    sim.getImportManager().importMeshFiles(mesh);
    List<Region> added = new ArrayList<Region>();
    for (Region r : sim.getRegionManager().getRegions()) {
      if (!before.contains(r)) {
        added.add(r);
      }
    }
    if (added.isEmpty()) {
      throw new IllegalStateException("import created no regions");
    }

    // ---- 3. one region, block faces fused; patches grouped into families
    if (added.size() > 1) {
      sim.println("MAP combining " + added.size() + " regions, fuse tol " + FUSE_TOL);
      mm.combineRegions(added, true, true, FUSE_TOL, true);
    }
    Region target = null;
    for (Region r : sim.getRegionManager().getRegions()) {
      if (!before.contains(r)) {
        if (target != null) {
          throw new IllegalStateException("combine left several new regions");
        }
        target = r;
      }
    }
    target.setPresentationName("fluid_target");
    group(sim, mm, target.getBoundaryManager());
    checkBoundaries(fluid, target);
    sim.println("MAP target: " + cells(sim, target) + " cells");

    // ---- 4. replace mesh, interpolating the solution
    sim.println("MAP replace mesh, " + (higherOrder ? "higher-order stencil" : "nearest neighbour"));
    mm.replaceMesh(fluid, target, higherOrder);

    // ---- 5. name and save
    Collection<Region> left = sim.getRegionManager().getRegions();
    if (left.size() != 1) {
      throw new IllegalStateException("expected 1 region after replace, got " + left.size());
    }
    Region result = left.iterator().next();
    sim.println("MAP region after replace: '" + result.getPresentationName() + "'");
    result.setPresentationName("fluid");
    sim.println("MAP result: " + sim.getRegionManager().getRegions().size() + " region(s), fluid "
        + cells(sim, result) + " cells, iteration "
        + sim.getSimulationIterator().getCurrentIteration());
    sim.saveState(out);
    sim.println("MAP saved " + out);
  }

  // Same grouping as JoinAndGroup.java, on the target region's boundaries.
  private void group(Simulation sim, MeshManager mm, BoundaryManager bm) {
    Map<String, List<String>> families = readFamilies(resolvePath("patch_families.csv"));
    for (Map.Entry<String, List<String>> e : families.entrySet()) {
      String family = e.getKey();
      List<Boundary> members = new ArrayList<Boundary>();
      for (String name : e.getValue()) {
        Boundary b = bm.hasObject(name);
        if (b != null) {
          members.add(b);
        }
      }
      if (members.size() != e.getValue().size()) {
        throw new IllegalStateException(family + ": found " + members.size()
            + " of " + e.getValue().size() + " patches in the target mesh");
      }
      if (members.size() > 1) {
        mm.combineBoundaries(members);
      }
      Boundary survivor = null;
      for (String name : e.getValue()) {
        Boundary b = bm.hasObject(name);
        if (b != null) {
          if (survivor != null) {
            throw new IllegalStateException(family + ": combine left several boundaries");
          }
          survivor = b;
        }
      }
      survivor.setPresentationName(family);
    }
  }

  // Replace Mesh needs the same number of boundaries with the same names.
  private void checkBoundaries(Region src, Region dst) {
    Set<String> a = new TreeSet<String>();
    Set<String> b = new TreeSet<String>();
    for (Boundary x : src.getBoundaryManager().getBoundaries()) {
      a.add(x.getPresentationName());
    }
    for (Boundary x : dst.getBoundaryManager().getBoundaries()) {
      b.add(x.getPresentationName());
    }
    if (!a.equals(b)) {
      throw new IllegalStateException("boundaries differ: source " + a + ", target " + b);
    }
    getActiveSimulation().println("MAP boundaries match: " + b);
  }

  private long cells(Simulation sim, Region r) {
    FvRepresentation fv = (FvRepresentation)
        sim.getRepresentationManager().getObject("Volume Mesh");
    for (FvRegion fr : fv.getFvRegionManager().getObjects()) {
      if (fr.getRegion() == r) {
        return fr.getCellCount();
      }
    }
    return -1;
  }

  // family -> STAR boundary names, from "name,family" lines ('#' = comment)
  private Map<String, List<String>> readFamilies(String path) {
    Map<String, List<String>> fam = new LinkedHashMap<String, List<String>>();
    try (BufferedReader br = new BufferedReader(new FileReader(path))) {
      String line;
      while ((line = br.readLine()) != null) {
        line = line.trim();
        if (line.isEmpty() || line.startsWith("#")) {
          continue;
        }
        String[] f = line.split(",");
        fam.computeIfAbsent(f[1].trim(), k -> new ArrayList<String>()).add(f[0].trim());
      }
    } catch (IOException ex) {
      throw new RuntimeException("cannot read " + path, ex);
    }
    return fam;
  }
}
