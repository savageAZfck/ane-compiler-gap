// CoreML shard loader for the -14 receipt.
// Reads conversion_manifest.json, loads each compiled shard with .all, and
// keeps every model alive. Stops on the first error.
import CoreML
import Foundation

let args = CommandLine.arguments
guard args.count >= 2 else { fputs("usage: coreml_shard_load <shard_dir>\n", stderr); exit(1) }
let dir = URL(fileURLWithPath: args[1])
let manifestData = try Data(contentsOf: dir.appendingPathComponent("conversion_manifest.json"))
let root = try JSONSerialization.jsonObject(with: manifestData) as! [String: Any]
let shardNames = ((root["shards"] as! [[String: Any]]).compactMap { $0["compiled_path"] as? String }).sorted()
let cfg = MLModelConfiguration()
cfg.computeUnits = .all
var models: [MLModel] = []
let startAll = Date()
for (i, name) in shardNames.enumerated() {
    let t0 = Date()
    do {
        let m = try MLModel(contentsOf: dir.appendingPathComponent(name), configuration: cfg)
        models.append(m)
        print(String(format: "loaded %d/%d %@ %.2fs total %.2fs", i + 1, shardNames.count, name, Date().timeIntervalSince(t0), Date().timeIntervalSince(startAll)))
        fflush(stdout)
    } catch {
        print(String(format: "ERROR after %d/%d loaded at %@: %@", i, shardNames.count, name, String(describing: error)))
        fflush(stdout)
        exit(2)
    }
}
print("ALL \(models.count) LOADED")
