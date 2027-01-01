property _cli : cs._CLI
property componentVersion : Text
property defaultTimeout : Integer

Class constructor($target : Text)
	This._cli:=cs._CLI.new("chatterbox-tts"; $target)
	This.componentVersion:="21.0.0"
	This.defaultTimeout:=30

// Report the bundled CLI version and check it is the version this class documents.
Function version()->$result : Object
	var $decoded : Object
	$result:=This._decode(This._cli.execute(New collection("--version")))
	If (Not($result.ok))
		return $result
	End if
	$decoded:=$result.value
	If (Value type($decoded.version)#Is text)
		$result.ok:=False
		$result.error:=New object("code"; "invalid_protocol"; "message"; "CLI version response has no text version")
		return $result
	End if
	If ($decoded.version#This.componentVersion)
		$result.ok:=False
		$result.error:=New object("code"; "version_mismatch"; "message"; "Bundled CLI reports "+$decoded.version+", this component expects "+This.componentVersion)
		return $result
	End if

// Diagnose runtime, cache, model and audio devices. The CLI exit status stays 0
// for a completed diagnosis; value.ok carries the health verdict.
Function doctor($options : Object)->$result : Object
	$result:=This._decode(This._invoke("doctor"; $options; This.defaultTimeout))

Function models($options : Object)->$result : Object
	$result:=This._decode(This._invoke("models"; $options; This.defaultTimeout))

Function voices($options : Object)->$result : Object
	$result:=This._decode(This._invoke("voices"; $options; This.defaultTimeout))

Function devices()->$result : Object
	$result:=This._decode(This._cli.execute(New collection("devices")))

Function status($options : Object)->$result : Object
	$result:=This._decode(This._invoke("status"; $options; This.defaultTimeout))

// Download one quantization of the pinned model revision into the cache folder.
Function downloadModel($quantization : Text; $options : Object)->$result : Object
	var $request : Object
	$request:=New object
	If ($quantization#"")
		$request.quantization:=$quantization
	End if
	If ($options#Null)
		var $key : Text
		For each ($key; OB Keys($options))
			$request[$key]:=$options[$key]
		End for each
	End if
	$result:=This._decode(This._invoke("download-model"; $request; 3600))

// Synthesize speech. $request carries text, voice and output settings:
//   text, voice, output:{file,mode,device,overwrite}, quantization, cacheFolder,
//   voiceRegistry, temperature, topK, topP, repetitionPenalty, maxNewTokens,
//   seed, streaming, threads, requestId, timeoutSeconds
Function synthesize($request : Object)->$result : Object
	var $document; $temporary : Object
	var $timeout : Integer
	If ($request=Null)
		$result:=New object("ok"; False; "error"; New object("code"; "invalid_request"; "message"; "A synthesis request object is required"))
		return $result
	End if
	$document:=This._document($request)
	If (Not($document.success))
		$result:=New object("ok"; False; "error"; $document.error)
		return $result
	End if
	$timeout:=300
	If (This._isNumber($request.timeoutSeconds))
		$timeout:=$request.timeoutSeconds
	End if
	$temporary:=This._writeRequest($document.value)
	If (Not($temporary.success))
		$result:=New object("ok"; False; "error"; $temporary.error)
		return $result
	End if
	$result:=This._decode(This._cli.execute(New collection("synthesize"; "--request"; $temporary.file); $timeout))
	$temporary.file.delete()
	return $result

// Convenience wrapper: text, a reference voice and an output WAV file.
Function synthesizeToFile($text : Text; $voice : Variant; $output : Variant)->$result : Object
	var $request : Object
	$request:=New object("text"; $text)
	If ($voice#Null)
		$request.voice:=$voice
	End if
	$request.output:=New object("file"; $output; "overwrite"; True)
	$result:=This.synthesize($request)

// Internal: run a subcommand with the cache/registry options a caller may supply.
Function _invoke($command : Text; $options : Object; $timeout : Integer)->$result : Object
	var $arguments : Collection
	var $value : Variant
	$arguments:=New collection($command)
	If ($timeout<=0)
		$timeout:=This.defaultTimeout
	End if
	If ($options#Null)
		$value:=This._optionPath($options; "cacheFolder")
		If ($value#Null)
			$arguments.push("--cache")
			$arguments.push($value)
		End if
		$value:=This._optionPath($options; "voiceRegistry")
		If ($value#Null)
			$arguments.push("--voice-registry")
			$arguments.push($value)
		End if
		$value:=This._optionText($options; "voice")
		If ($value#"")
			$arguments.push("--voice")
			$arguments.push($value)
		End if
		$value:=This._optionText($options; "quantization")
		If ($value#"")
			$arguments.push("--quantization")
			$arguments.push($value)
		End if
		If ($options.verify=True)
			$arguments.push("--verify")
		End if
	End if
	$result:=This._cli.execute($arguments; $timeout)

// Internal: read a Text option, or "" when absent or of another type.
Function _optionText($options : Object; $key : Text)->$value : Text
	var $raw : Variant
	$value:=""
	If ($options#Null)
		$raw:=$options[$key]
		If (Value type($raw)=Is text)
			$value:=$raw
		End if
	End if

// Internal: read a Text/File/Folder option as a native path, or Null when absent.
Function _optionPath($options : Object; $key : Text)->$value : Variant
	var $raw : Variant
	var $path : Object
	If ($options=Null)
		return Null
	End if
	$raw:=$options[$key]
	If (Not(This._isPathLike($raw)))
		return Null
	End if
	$path:=This._path($raw)
	If (Not($path.success))
		return Null
	End if
	$value:=$path.value

// Internal: Text, 4D.File and 4D.Folder are accepted path inputs.
Function _isPathLike($value : Variant)->$ok : Boolean
	$ok:=False
	Case of
		: (Value type($value)=Is text)
			$ok:=True
		: (Value type($value)=Is object)
			If (OB Instance of($value; 4D.File))
				$ok:=True
			Else
				If (OB Instance of($value; 4D.Folder))
					$ok:=True
				End if
			End if
	End case

// Internal: numeric options are JSON numbers, so Real and Integer both qualify.
Function _isNumber($value : Variant)->$ok : Boolean
	$ok:=False
	Case of
		: (Value type($value)=Is real)
			$ok:=True
		: (Value type($value)=Is integer)
			$ok:=True
	End case

// Internal: translate a 4D request object into the CLI request document.
Function _document($request : Object)->$document : Object
	var $value; $output; $translated : Object
	var $path : Object
	$translated:=New object
	$document:=New object("success"; True)
	If (Value type($request.text)=Is text)
		$translated.text:=$request.text
	End if
	If (This._isPathLike($request.voice))
		$path:=This._path($request.voice)
		If ($path.success)
			$translated.voice:=$path.value
		End if
	End if
	$output:=New object
	If (This._isPathLike($request.output))
		$output.file:=This._path($request.output).value
		If (Value type($request.overwrite)=Is boolean)
			$output.overwrite:=$request.overwrite
		End if
		$translated.output:=$output
	Else
		If (Value type($request.output)=Is object)
			$output:=New object
			If (This._isPathLike($request.output.file))
				$output.file:=This._path($request.output.file).value
			End if
			If (Value type($request.output.mode)=Is text)
				$output.mode:=$request.output.mode
			End if
			If (Value type($request.output.device)=Is text)
				$output.device:=$request.output.device
			End if
			If (Value type($request.output.overwrite)=Is boolean)
				$output.overwrite:=$request.output.overwrite
			End if
			$translated.output:=$output
		End if
	End if
	If (This._isPathLike($request.cacheFolder))
		$path:=This._path($request.cacheFolder)
		If ($path.success)
			$translated.cache_folder:=$path.value
		End if
	End if
	If (This._isPathLike($request.voiceRegistry))
		$path:=This._path($request.voiceRegistry)
		If ($path.success)
			$translated.voice_registry:=$path.value
		End if
	End if
	If (Value type($request.quantization)=Is text)
		$translated.quantization:=$request.quantization
	End if
	If (Value type($request.streaming)=Is text)
		$translated.streaming:=$request.streaming
	End if
	If (Value type($request.requestId)=Is text)
		$translated.request_id:=$request.requestId
	End if
	If (This._isNumber($request.temperature))
		$translated.temperature:=$request.temperature
	End if
	If (This._isNumber($request.topK))
		$translated.top_k:=$request.topK
	End if
	If (This._isNumber($request.topP))
		$translated.top_p:=$request.topP
	End if
	If (This._isNumber($request.repetitionPenalty))
		$translated.repetition_penalty:=$request.repetitionPenalty
	End if
	If (This._isNumber($request.maxNewTokens))
		$translated.max_new_tokens:=$request.maxNewTokens
	End if
	If (This._isNumber($request.seed))
		$translated.seed:=$request.seed
	End if
	If (This._isNumber($request.threads))
		$translated.threads:=$request.threads
	End if
	$document.value:=$translated

// Internal: accept Text paths, 4D.File and 4D.Folder; return a native path.
Function _path($source : Variant)->$path : Object
	var $file : 4D.File
	var $folder : 4D.Folder
	Case of
		: (Value type($source)=Is text)
			If ($source="")
				$path:=New object("success"; False; "error"; New object("code"; "invalid_request"; "message"; "A path must not be empty"))
			Else
				$path:=New object("success"; True; "value"; $source)
			End if
		: (Value type($source)=Is object)
			If (OB Instance of($source; 4D.File))
				$file:=$source
				$path:=New object("success"; True; "value"; cs._Process.new().posixPath($file))
			Else
				If (OB Instance of($source; 4D.Folder))
					$folder:=$source
					$path:=New object("success"; True; "value"; cs._Process.new().posixPath($folder))
				Else
					$path:=New object("success"; False; "error"; New object("code"; "invalid_request"; "message"; "A path must be Text, 4D.File or 4D.Folder"))
				End if
			End if
		Else
			$path:=New object("success"; False; "error"; New object("code"; "invalid_request"; "message"; "A path must be Text, 4D.File or 4D.Folder"))
	End case

// Internal: persist the request document for `--request`.
Function _writeRequest($document : Object)->$temporary : Object
	var $folder : 4D.Folder
	var $file : 4D.File
	var $temporaryPath : Text
	$temporary:=New object("success"; True)
	// `Folder(fk temporary folder)` is not usable in this host and the folder may
	// not exist yet, so resolve the text path, convert it and create it if needed.
	$temporaryPath:=Get 4D folder(fk temporary folder)
	If (Is Windows)
		$folder:=Folder($temporaryPath; fk platform path)
	Else
		$folder:=Folder(Convert path system to POSIX($temporaryPath); fk posix path)
	End if
	If (Not($folder.exists))
		$folder.create()
	End if
	If (Not($folder.exists))
		$temporary:=New object("success"; False; "error"; New object("code"; "request_unwritable"; "message"; "Cannot create the temporary folder "+$folder.path))
		return $temporary
	End if
	$file:=$folder.file("chatterbox-tts-"+Generate UUID+".json")
	// `create()` is a procedure here, so verify the file through `exists`.
	$file.create()
	If (Not($file.exists))
		$temporary:=New object("success"; False; "error"; New object("code"; "request_unwritable"; "message"; "Cannot create "+$file.path))
		return $temporary
	End if
	$file.setText(JSON Stringify($document))
	$temporary.file:=$file

// Internal: decode JSON Lines output. Events arrive first, the terminal envelope last.
Function _decode($result : Object)->$decoded : Object
	var $payload : Variant
	var $events : Collection
	var $lines : Collection
	var $line; $previous : Text
	var $parseErrors : Collection
	var CLI_LastErrors : Collection
	$events:=New collection
	$decoded:=$result
	If (Not($result.ok))
		$decoded:=This._decodeError($result)
		return $decoded
	End if
	$lines:=Split string($result.stdout; "\n"; sk ignore empty strings)
	If ($lines.length=0)
		$decoded.ok:=False
		$decoded.error:=New object("code"; "invalid_protocol"; "message"; "CLI produced no output")
		return $decoded
	End if
	For each ($line; $lines)
		$previous:=Method called on error(ek local)
		CLI_LastErrors:=Null
		ON ERR CALL("_CaptureError"; ek local)
		$payload:=JSON Parse($line)
		ON ERR CALL($previous; ek local)
		$parseErrors:=CLI_LastErrors
		CLI_LastErrors:=Null
		If (($parseErrors#Null) | (Value type($payload)#Is object))
			$decoded.ok:=False
			$decoded.error:=New object("code"; "invalid_protocol"; "message"; "CLI output must be JSON Lines"; "details"; $parseErrors)
			return $decoded
		End if
		If ((Value type($payload.protocol)#Is real) & (Value type($payload.protocol)#Is longint))
			$decoded.ok:=False
			$decoded.error:=New object("code"; "invalid_protocol"; "message"; "Unsupported CLI protocol version")
			return $decoded
		End if
		If ($payload.protocol#1)
			$decoded.ok:=False
			$decoded.error:=New object("code"; "invalid_protocol"; "message"; "Unsupported CLI protocol version")
			return $decoded
		End if
		If (Value type($payload.event)=Is text)
			$events.push($payload)
		Else
			$decoded.envelope:=$payload
		End if
	End for each
	If (Value type($decoded.envelope)#Is object)
		$decoded.ok:=False
		$decoded.error:=New object("code"; "invalid_protocol"; "message"; "CLI output has no terminal envelope")
		return $decoded
	End if
	If (Value type($decoded.envelope.ok)=Is boolean)
		If ($decoded.envelope.ok=False)
			$decoded.ok:=False
			$decoded.error:=$decoded.envelope.error
			return $decoded
		End if
	Else
		If (Value type($decoded.envelope.version)=Is text)
			$decoded.value:=$decoded.envelope
			$decoded.events:=$events
			return $decoded
		End if
		$decoded.ok:=False
		$decoded.error:=New object("code"; "invalid_protocol"; "message"; "CLI envelope has no boolean ok")
		return $decoded
	End if
	If (Value type($decoded.envelope.value)#Is object)
		$decoded.ok:=False
		$decoded.error:=New object("code"; "invalid_protocol"; "message"; "CLI envelope has no value object")
		return $decoded
	End if
	$decoded.value:=$decoded.envelope.value
	$decoded.events:=$events

// Internal: describe a failed process, preferring the CLI's own error envelope.
Function _decodeError($result : Object)->$decoded : Object
	var $payload : Variant
	var $previous : Text
	var CLI_LastErrors : Collection
	$decoded:=$result
	If (Value type($result.stderr)=Is text)
		If ($result.stderr#"")
			$previous:=Method called on error(ek local)
			CLI_LastErrors:=Null
			ON ERR CALL("_CaptureError"; ek local)
			$payload:=JSON Parse($result.stderr)
			ON ERR CALL($previous; ek local)
			CLI_LastErrors:=Null
			If ((CLI_LastErrors=Null) & (Value type($payload)=Is object))
				If (Value type($payload.error)=Is object)
					$decoded.error:=$payload.error
					return $decoded
				End if
			End if
		End if
	End if
	If (Value type($result.error)=Is object)
		$decoded.error:=$result.error
	Else
		$decoded.error:=New object("code"; "cli_error"; "message"; "CLI execution failed")
	End if
