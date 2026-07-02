import Foundation
import PackagePlugin

// Default release coordinates — update when a new model release is published.
private let defaultOwner = "nburns"
private let defaultRepo  = "llmlingua-swift"
private let defaultTag   = "models-v1"
private let assetName    = "llmlingua2-int8.mlpackage.zip"

@main
struct DownloadModelPlugin: CommandPlugin {
    func performCommand(context: PluginContext, arguments: [String]) throws {
        var args = ArgumentExtractor(arguments)

        let owner  = args.extractOption(named: "owner").last  ?? defaultOwner
        let repo   = args.extractOption(named: "repo").last   ?? defaultRepo
        let tag    = args.extractOption(named: "tag").last    ?? defaultTag
        let outDir = args.extractOption(named: "output").last
            .map { URL(fileURLWithPath: $0) }
            ?? URL(fileURLWithPath: context.package.directory.string).appending(path: "Model")

        let url = try releaseURL(owner: owner, repo: repo, tag: tag, asset: assetName)

        let packagePath = outDir.appending(path: "llmlingua2.mlpackage")
        if FileManager.default.fileExists(atPath: packagePath.path) {
            print("Model already present at \(packagePath.path)")
            return
        }

        try FileManager.default.createDirectory(at: outDir, withIntermediateDirectories: true)

        print("Downloading \(url) ...")
        let zipPath = outDir.appending(path: assetName)
        let (data, response) = try syncRequest(url: url)
        guard let http = response as? HTTPURLResponse, http.statusCode == 200 else {
            let status = (response as? HTTPURLResponse)?.statusCode ?? -1
            throw PluginError.downloadFailed(url: url, status: status)
        }
        try data.write(to: zipPath)

        print("Verifying checksum...")
        let sha256URL = try releaseURL(owner: owner, repo: repo, tag: tag, asset: "\(assetName).sha256")
        let (sha256Data, sha256Response) = try syncRequest(url: sha256URL)
        guard let sha256Http = sha256Response as? HTTPURLResponse, sha256Http.statusCode == 200 else {
            let status = (sha256Response as? HTTPURLResponse)?.statusCode ?? -1
            throw PluginError.downloadFailed(url: sha256URL, status: status)
        }
        // shasum output format: "<hash>  <filename>"
        guard let expectedHash = String(data: sha256Data, encoding: .utf8)?
                .trimmingCharacters(in: .whitespacesAndNewlines)
                .components(separatedBy: .whitespaces).first else {
            throw PluginError.checksumParseFailed(url: sha256URL)
        }
        let pipe = Pipe()
        let shaProc = Process()
        shaProc.executableURL = URL(fileURLWithPath: "/usr/bin/shasum")
        shaProc.arguments = ["-a", "256", zipPath.path]
        shaProc.standardOutput = pipe
        try shaProc.run()
        shaProc.waitUntilExit()
        let actualHash = String(data: pipe.fileHandleForReading.readDataToEndOfFile(), encoding: .utf8)?
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .components(separatedBy: .whitespaces).first ?? ""
        guard actualHash == expectedHash else {
            try? FileManager.default.removeItem(at: zipPath)
            throw PluginError.checksumMismatch(expected: expectedHash, actual: actualHash)
        }

        print("Extracting...")
        let proc = try Process.run(
            URL(fileURLWithPath: "/usr/bin/unzip"),
            arguments: ["-q", zipPath.path, "-d", outDir.path]
        )
        proc.waitUntilExit()

        guard proc.terminationStatus == 0,
              FileManager.default.fileExists(atPath: packagePath.path) else {
            throw PluginError.extractionFailed(expected: packagePath)
        }
        try FileManager.default.removeItem(at: zipPath)

        print("Model ready at \(packagePath.path)")
        print("")
        print("Next steps:")
        print("  1. In Xcode, drag llmlingua2.mlpackage into your app target's resources.")
        print("     (vocab.txt is bundled with the package — no need to add it separately.)")
        print("  2. In code: let compressor = try Compressor(bundle: .main)")
    }

    // URLSession has no synchronous API; use a semaphore inside a plugin
    // (plugins don't have an async entry point).
    private func syncRequest(url: URL) throws -> (Data, URLResponse) {
        var result: Result<(Data, URLResponse), Error>?
        let sem = DispatchSemaphore(value: 0)
        URLSession.shared.dataTask(with: url) { data, response, error in
            if let error {
                result = .failure(error)
            } else if let data, let response {
                result = .success((data, response))
            } else {
                result = .failure(URLError(.unknown))
            }
            sem.signal()
        }.resume()
        sem.wait()
        return try result!.get()
    }

    private func releaseURL(owner: String, repo: String, tag: String, asset: String) throws -> URL {
        var c = URLComponents()
        c.scheme = "https"
        c.host = "github.com"
        c.path = "/\(owner)/\(repo)/releases/download/\(tag)/\(asset)"
        guard let url = c.url else {
            throw PluginError.invalidReleaseURL(owner: owner, repo: repo, tag: tag)
        }
        return url
    }
}

enum PluginError: Error, CustomStringConvertible {
    case downloadFailed(url: URL, status: Int)
    case checksumParseFailed(url: URL)
    case checksumMismatch(expected: String, actual: String)
    case extractionFailed(expected: URL)
    case invalidReleaseURL(owner: String, repo: String, tag: String)

    var description: String {
        switch self {
        case .downloadFailed(let url, let status):
            return "Download failed (HTTP \(status)): \(url)\nCheck that the release exists: https://github.com/\(defaultOwner)/\(defaultRepo)/releases"
        case .checksumParseFailed(let url):
            return "Could not parse SHA-256 from \(url)"
        case .checksumMismatch(let expected, let actual):
            return "SHA-256 mismatch — expected \(expected), got \(actual)\nThe downloaded file may be corrupt; try again."
        case .extractionFailed(let path):
            return "Extraction succeeded but \(path.lastPathComponent) not found at \(path.path)"
        case .invalidReleaseURL(let owner, let repo, let tag):
            return "Could not construct a valid GitHub release URL for \(owner)/\(repo)@\(tag) — check that --owner, --repo, and --tag contain no spaces or invalid URL characters."
        }
    }
}
