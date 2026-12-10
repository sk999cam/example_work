// JoinAndGroup.java -- setup doc steps 3 and 4.
//
// 3. Combine the per-block regions into one region "fluid", fusing the
//    coincident (point-matched) block faces into interior faces.
// 4. Combine the per-patch boundaries into the 8 families listed in
//    patch_families.csv (next to this macro) and name them after the family.
// Saves the sim in place.
//
// batch: starccm+ -batch macros/JoinAndGroup.java <case>.sim

package macro;

import java.io.*;
import java.util.*;
import star.common.*;
import star.base.neo.*;

public class JoinAndGroup extends StarMacro {

  // Absolute fuse tolerance (m). Block faces match to ~1e-13 m; the smallest
  // cell edge is the 22 um hole-wall spacing.
  static final double FUSE_TOL = 1.0e-7;

  public void execute() {
    execute0();
  }

  private void execute0() {
    Simulation sim = getActiveSimulation();
    MeshManager mm = sim.getMeshManager();

    // ---- 3. one region, block faces fused
    Collection<Region> regions = sim.getRegionManager().getRegions();
    if (regions.size() > 1) {
      sim.println("Combining " + regions.size() + " regions, fuse tol " + FUSE_TOL);
      mm.combineRegions(new ArrayList<Region>(regions), true, true, FUSE_TOL, true);
    }
    regions = sim.getRegionManager().getRegions();
    if (regions.size() != 1) {
      throw new IllegalStateException("expected 1 region, got " + regions.size());
    }
    Region region = regions.iterator().next();
    region.setPresentationName("fluid");
    BoundaryManager bm = region.getBoundaryManager();

    // ---- 4. group patches into families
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
      if (members.isEmpty()) {
        if (bm.hasObject(family) != null) {
          sim.println(family + ": already grouped");
          continue;
        }
        throw new IllegalStateException(family + ": no patches found");
      }
      if (members.size() != e.getValue().size()) {
        throw new IllegalStateException(family + ": found " + members.size()
            + " of " + e.getValue().size() + " patches");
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
      sim.println(family + ": " + members.size() + " patches");
    }

    sim.saveState(sim.getSessionDir() + File.separator
        + sim.getPresentationName() + ".sim");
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
