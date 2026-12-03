// Local (Windows) re-simulation runner for the micropillar resim model.
// Does what the model's set_params_call / data_out_call / node_out_call methods do on Iridis, but with paths taken
// from LocalResim.properties in COMSOL's user file folder (~/.comsol/v64/applications/files/user/minas;
// with the default "limited" file permission COMSOL only lets Java read/write under its own file folders) (COMSOL's default security settings block environment variables):
//   MPH     model file (.mph)
//   PARAMS  design CSV (line 0 names, line 1 units, then one design per line) - same format as <ID>_params.csv
//   OUT     output CSV for the reflection table (tbl1), same format as <ID>_dataout.csv
//   NODES   optional: output file for the field/node export (data1 on dset2)
//   FREQS   optional: override the frequency list of the frequency-domain step, e.g. "range(27,0.025,28)" (THz)
//   SAVE    optional: save the solved model here
//   INSPECT optional: "1" = print the study structure and exit
// COMSOL's security preferences also block reading the user.home system property, so the folder is filled in at
// build time: run_fieldmaps.py (build(), or --build-only) writes a copy of this file with @WORK@ replaced by the folder
// to build/ (git-ignored) and compiles it there with comsolcompile. Run (from build/):  comsolbatch -inputfile LocalResim.class
// Use forward slashes in the paths.
import com.comsol.model.*;
import com.comsol.model.util.*;
import java.io.*;
import java.util.*;

public class LocalResim {
  public static void main(String[] args) { run(); }

  static final String WORK = "@WORK@";  // COMSOL user file folder, filled in by run_fieldmaps.build()
  static Properties P = new Properties();
  static String env(String k) { String v = P.getProperty(k); return v == null || v.trim().isEmpty() ? null : v.trim(); }

  public static Model run() {
    if (WORK.startsWith("@")) throw new RuntimeException("build with run_fieldmaps.py --build-only (fills in the COMSOL user file folder)");
    try (Reader r = new FileReader(WORK + "/LocalResim.properties")) { P.load(r); } catch (IOException e) { throw new RuntimeException(e); }
    Model model;
    try { model = ModelUtil.load("m", env("MPH")); } catch (IOException e) { throw new RuntimeException(e); }
    StudyFeatureList feats = model.study("std1").feature();
    for (String t : feats.tags()) {
      StudyFeature f = feats.get(t);
      System.out.println("std1/" + t + " : " + f.getType());
      for (String p : new String[]{"plist", "pname", "punit", "plistarr"}) {
        try { System.out.println("   " + p + " = " + Arrays.toString(f.getStringArray(p))); } catch (Exception e) {}
      }
    }
    if ("1".equals(env("INSPECT"))) return model;

    if (env("FREQS") != null) {
      for (String t : feats.tags()) {
        if (feats.get(t).getType().toLowerCase().contains("frequency")) {
          feats.get(t).set("plist", env("FREQS"));
          System.out.println("frequency list of " + t + " -> " + env("FREQS"));
        }
      }
    }

    // ---- set_params_call, with a local path
    List<String[]> rows = new ArrayList<>();
    try (BufferedReader r = new BufferedReader(new FileReader(env("PARAMS")))) {
      String line;
      while ((line = r.readLine()) != null) {
        if (line.trim().isEmpty()) continue;
        String[] c = line.split(",");
        for (int i = 0; i < c.length; i++) c[i] = c[i].trim();
        rows.add(c);
      }
    } catch (IOException e) { throw new RuntimeException(e); }
    int cols = rows.get(0).length;
    String pNames = String.join(",", rows.get(0)), pUnits = String.join(",", rows.get(1));
    String[] pValues = new String[cols];
    for (int c = 0; c < cols; c++) {
      StringBuilder b = new StringBuilder(rows.get(2)[c]);
      for (int i = 3; i < rows.size(); i++) b.append(",").append(rows.get(i)[c]);
      pValues[c] = b.toString();
    }
    StudyFeature ps = model.study("std1").feature("param");
    ps.set("plistarr", pValues);
    ps.set("pname", pNames);
    ps.set("punit", pUnits);
    System.out.println("designs: " + (rows.size() - 2) + "  params: " + pNames);

    long t0 = System.currentTimeMillis();
    model.study("std1").run();
    System.out.println("solved in " + (System.currentTimeMillis() - t0) / 1000 + " s");

    // ---- data_out_call
    model.result().numerical("gev1").set("data", "dset2");
    model.result().numerical("gev1").set("table", "tbl1");
    model.result().numerical("gev1").setResult();
    model.result().export("tbl1").set("filename", env("OUT"));
    model.result().export("tbl1").run();
    System.out.println("wrote " + env("OUT"));

    // ---- node_out_call (fields), optional
    if (env("NODES") != null) {
      model.result().export("data1").set("data", "dset2");
      model.result().export("data1").set("filename", env("NODES"));
      model.result().export("data1").set("parameterlayout", "rows");
      model.result().export("data1").run();
      System.out.println("wrote " + env("NODES"));
    }
    if (env("SAVE") != null) {
      try { model.save(env("SAVE")); } catch (IOException e) { throw new RuntimeException(e); }
    }
    return model;
  }
}
