//%attributes = {"invisible":true}
var $ignored : Integer
var $parameter; $target; $name; $folderPath; $voicePath; $expectedPath : Text
var $request; $result; $report; $options : Object
var $tool : cs.Chatterbox.TTS
var $requestFile; $statusFile; $voiceFile; $outputFile; $renamedExecutable : 4D.File
var $cacheFolder : 4D.Folder
var $blob : Blob
var $invalid : Variant
var HOST_StatusFile : 4D.File
var HOST_Phase : Text
var HOST_PreviousHandler : Text
$ignored:=Get database parameter(User param value; $parameter)
If (Is Windows)
	$requestFile:=File($parameter; fk platform path)
Else
	$requestFile:=File($parameter; fk posix path)
End if
$request:=JSON Parse($requestFile.getText())
If (Is Windows)
	$statusFile:=File($request.status; fk platform path)
Else
	$statusFile:=File($request.status; fk posix path)
End if
$statusFile.setText("{\"success\":false,\"phase\":\"starting\"}")
HOST_StatusFile:=$statusFile
HOST_Phase:="constructor"
HOST_PreviousHandler:=Method called on error(ek local)
ON ERR CALL("Host_error"; ek local)
$target:="macOS-universal"
If (Is Windows)
	$target:="Windows-x64"
End if
$tool:=cs.Chatterbox.TTS.new($target)
$report:=New object("success"; True; "finished"; False; "cases"; New collection)
$report.compiled:=$tool._cli.compiled
HOST_Phase:="renamed executable"
If (Is Windows)
	$renamedExecutable:=File($request.executable; fk platform path)
Else
	$renamedExecutable:=File($request.executable; fk posix path)
End if
$report.renamedExecutable:=cs.Chatterbox._Process.new().execute($renamedExecutable; New collection("--version"))
If (Not($report.renamedExecutable.ok))
	$report.success:=False
End if
HOST_Phase:="fixture inputs"
$cacheFolder:=$statusFile.parent.folder("cache")
If (Is Windows)
	$voiceFile:=File($request.voice; fk platform path)
Else
	$voiceFile:=File($request.voice; fk posix path)
End if
$voicePath:=$voiceFile.path
If (Is Windows)
	$voicePath:=$voiceFile.platformPath
End if
$outputFile:=$statusFile.parent.file("synthesized output.wav")
HOST_Phase:="version"
If ($request.expectCompiled#$report.compiled)
	$report.success:=False
End if
$result:=$tool.version()
$report.cases.push($result)
If (Not($result.ok))
	$report.success:=False
Else
	If ($result.value.version#"21.0.1")
		$report.success:=False
	End if
	If ($result.value.protocol#1)
		$report.success:=False
	End if
End if
$report.version:=$result
HOST_Phase:="model metadata"
$report.models:=$tool.models(New object("cacheFolder"; $cacheFolder))
If (Not($report.models.ok))
	$report.success:=False
Else
	If ($report.models.value.model.quantizations.q4f16.files#13)
		$report.success:=False
	End if
End if
HOST_Phase:="voice registry"
$report.voices:=$tool.voices(New object("voiceRegistry"; $statusFile.parent.folder("voices")))
If (Not($report.voices.ok))
	$report.success:=False
End if
HOST_Phase:="audio devices"
$report.devices:=$tool.devices()
If (Not($report.devices.ok))
	$report.success:=False
End if
HOST_Phase:="malformed protocol"
$result:=$tool._decode(New object("ok"; True; "stdout"; "not json"; "stderr"; ""; "exitCode"; 0))
$report.protocol:=$result
If ($result.error.code#"invalid_protocol")
	$report.success:=False
End if
$report.protocolTypes:=New collection
For each ($name; New collection("{\"protocol\":true,\"message\":\"invalid\"}"; "{\"protocol\":false,\"message\":\"invalid\"}"))
	$result:=$tool._decode(New object("ok"; True; "stdout"; $name; "stderr"; ""; "exitCode"; 0))
	$report.protocolTypes.push($result)
	If ($result.ok | ($result.error.code#"invalid_protocol"))
		$report.success:=False
	End if
End for each
$result:=$tool._decode(New object("ok"; True; "stdout"; "{\"protocol\":null,\"message\":\"invalid\"}"; "stderr"; ""; "exitCode"; 0))
$report.protocolNull:=$result
If ($result.ok | ($result.error.code#"invalid_protocol"))
	$report.success:=False
End if
$report.protocolScalars:=New collection
For each ($name; New collection("true"; "false"; "null"; "1"; "[]"))
	$result:=$tool._decode(New object("ok"; True; "stdout"; $name; "stderr"; ""; "exitCode"; 0))
	$report.protocolScalars.push($result)
	If ($result.ok | ($result.error.code#"invalid_protocol"))
		$report.success:=False
	End if
End for each
$result:=$tool._decode(New object("ok"; True; "stdout"; "{\"protocol\":1}"; "stderr"; ""; "exitCode"; 0))
$report.protocolEnvelope:=$result
If ($result.ok | ($result.error.code#"invalid_protocol"))
	$report.success:=False
End if
$result:=$tool._decode(New object("ok"; True; "stdout"; "{\"protocol\":1,\"event\":\"started\"}\n{\"protocol\":1,\"ok\":true,\"value\":{\"marker\":1}}\n"; "stderr"; ""; "exitCode"; 0))
$report.protocolEvents:=$result
If (Not($result.ok))
	$report.success:=False
Else
	If (($result.events.length#1) | ($result.value.marker#1))
		$report.success:=False
	End if
End if
$result:=$tool._decode(New object("ok"; False; "stdout"; ""; "stderr"; "{\"protocol\":1,\"error\":{\"code\":\"invalid_arguments\",\"message\":\"bad\"}}\n"; "exitCode"; 2))
$report.protocolFailure:=$result
If ($result.ok | ($result.error.code#"invalid_arguments"))
	$report.success:=False
End if
HOST_Phase:="missing executable"
$result:=cs.Chatterbox._CLI.new("missing-cli"; $target).execute(New collection("--version"))
$report.missing:=$result
If ($result.error.code#"missing_executable")
	$report.success:=False
End if
$result:=cs.Chatterbox.TTS.new("unsupported-arm-target").version()
$report.unsupported:=$result
If ($result.error.code#"unsupported_architecture")
	$report.success:=False
End if
HOST_Phase:="launch failure"
$result:=cs.Chatterbox._Process.new().execute($requestFile; New collection)
$report.launch:=$result
If ($result.error.code#"launch_failed")
	$report.success:=False
End if
HOST_Phase:="File argument"
$result:=cs.Chatterbox._CLI.new("chatterbox-tts"; $target).execute(New collection("doctor"; "--voice"; $voiceFile; "--cache"; $cacheFolder))
$report.fileArgument:=$result
If (Not($result.ok))
	$report.success:=False
End if
HOST_Phase:="scalar arguments"
$report.rejectedArguments:=New collection
For each ($invalid; New collection(123; 1.25; True; False; Null; Current date; Current time; New collection; New object))
	$result:=cs.Chatterbox._Process.new().execute($requestFile; New collection($invalid))
	$report.rejectedArguments.push(New object("type"; Value type($invalid); "result"; $result))
	If ($result.ok | ($result.error.code#"invalid_argument"))
		$report.success:=False
	End if
End for each
HOST_Phase:="NUL arguments"
$report.rejectedNul:=New collection
For each ($name; New collection(Char(0)+"prefix"; "middle"+Char(0)+"suffix"; "trailing"+Char(0)))
	$result:=cs.Chatterbox._Process.new().execute($requestFile; New collection($name))
	$report.rejectedNul.push($result)
	If ($result.ok | ($result.error.code#"invalid_argument"))
		$report.success:=False
	End if
End for each
$report.missingFile:=cs.Chatterbox._Process.new().execute(Null; New collection)
$report.missingArguments:=cs.Chatterbox._Process.new().execute($requestFile; Null)
If ($report.missingFile.ok | ($report.missingFile.error.code#"invalid_argument"))
	$report.success:=False
End if
If ($report.missingArguments.ok | ($report.missingArguments.error.code#"invalid_argument"))
	$report.success:=False
End if
HOST_Phase:="Folder argument"
$result:=cs.Chatterbox._CLI.new("chatterbox-tts"; $target).execute(New collection("models"; "--cache"; $cacheFolder))
$report.folderArgument:=$result
If (Not($result.ok))
	$report.success:=False
End if
HOST_Phase:="model download"
$report.download:=$tool.downloadModel("q4f16"; New object("cacheFolder"; $cacheFolder))
If (Not($report.download.ok))
	$report.success:=False
End if
HOST_Phase:="synthesis request"
$report.synthesize:=$tool.synthesize(New object("text"; "Host fixture synthesis check."; \
	"voice"; $voiceFile; \
	"output"; New object("file"; $outputFile; "overwrite"; True); \
	"cacheFolder"; $cacheFolder; \
	"quantization"; "q4f16"; \
	"maxNewTokens"; 128; \
	"timeoutSeconds"; 900))
If (Not($report.synthesize.ok))
	$report.success:=False
Else
	$report.synthesizedText:=$report.synthesize.value.text.characters
	// The generated audio is stochastic; assert measured facts, not fixed samples.
	$report.semantics:=New object("durationMsPlausible"; False; "pathMatches"; False; "sizePlausible"; False; "sampleRateHeld"; False)
	// JSON Parse returns integers as Real, so accept both numeric types.
	$report.semantics.durationMsPlausible:=((Value type($report.synthesize.value.audio.duration_ms)=Is real) | (Value type($report.synthesize.value.audio.duration_ms)=Is longint)) & ($report.synthesize.value.audio.duration_ms>=200) & ($report.synthesize.value.audio.duration_ms<=60000)
	$report.semantics.sampleRateHeld:=($report.synthesize.value.audio.sample_rate=24000) & ($report.synthesize.value.audio.channels=1)
	If (Is Windows)
		$expectedPath:=$outputFile.platformPath
	Else
		$expectedPath:=Convert path system to POSIX($outputFile.platformPath)
	End if
	$report.semantics.pathMatches:=($report.synthesize.value.audio.path=$expectedPath)
	If (Not($report.semantics.durationMsPlausible) | Not($report.semantics.sampleRateHeld) | Not($report.semantics.pathMatches))
		$report.success:=False
	End if
End if
$report.synthesisAudio:=New object("exists"; $outputFile.exists)
If ($outputFile.exists)
	$report.synthesisAudio.size:=$outputFile.size
	$blob:=$outputFile.getContent()
	$report.synthesisAudio.header:=Substring(Convert to text($blob; "UTF-8"); 1; 4)
	If ($report.semantics#Null)
		$report.semantics.sizePlausible:=($report.synthesisAudio.size>4096) & ($report.synthesisAudio.size<20000000)
	End if
Else
	$report.success:=False
End if
HOST_Phase:="synthesis failures"
$report.missingVoice:=$tool.synthesize(New object("text"; "No reference voice."; "output"; New object("file"; $statusFile.parent.file("missing voice.wav")); "cacheFolder"; $cacheFolder))
If ($report.missingVoice.ok | ($report.missingVoice.error.code#"reference_voice_required"))
	$report.success:=False
End if
$report.badQuantization:=$tool.synthesize(New object("text"; "Unavailable quantization."; "voice"; $voiceFile; "output"; New object("file"; $statusFile.parent.file("bad quantization.wav")); "cacheFolder"; $cacheFolder; "quantization"; "bogus"))
If ($report.badQuantization.ok | ($report.badQuantization.error.code#"unsupported_quantization"))
	$report.success:=False
End if
$report.badRequest:=$tool.synthesize(New object("output"; New object("file"; $statusFile.parent.file("no text.wav")); "cacheFolder"; $cacheFolder))
If ($report.badRequest.ok)
	$report.success:=False
End if
$report.finished:=True
ON ERR CALL(HOST_PreviousHandler; ek local)
$statusFile.setText(JSON Stringify($report))
HOST_StatusFile:=Null
HOST_Phase:=""
HOST_PreviousHandler:=""
QUIT 4D
