import sys
import os
from dotenv import load_dotenv
from google import genai
from google.genai import types
from prompts import system_prompt
from call_function import available_functions, call_function

def main():
	load_dotenv()

	verbose = "--verbose" in sys.argv
	args = []
	for arg in sys.argv[1:]:
		if not arg.startswith("--"):
			args.append(arg)

	if not args:
		print("AI Code Assistant")
		print('\nUsage: python main.py "your prompt here" [--verbose]')
		print('Example: python main.py "How do I build a calculator app?"')
		sys.exit(1)

	api_key = os.environ.get("GEMINI_API_KEY")
	client = genai.Client(api_key=api_key)

	user_prompt = " ".join(args)

	if verbose:
		print(f"User prompt: {user_prompt}\n")

	messages = [
		types.Content(role="user", parts=[types.Part(text=user_prompt)]),
	]

	generate_content(client, messages, verbose)

	counter = 0
	while counter < 20:
		try:
			result = generate_content(client, messages, verbose)
			if result:
				print(result)
				break
			counter += 1

		except Exception as e:
			print(f"The following error occured {e}")
			break

def generate_content(client, messages, verbose):
	response = client.models.generate_content(
		model="gemini-2.0-flash-001",
		contents=messages,
		config=types.GenerateContentConfig(
			tools=[available_functions], system_instruction=system_prompt
		),
	)
	if verbose:
		print("Prompt tokens:", response.usage_metadata.prompt_token_count)
		print("Response tokens:", response.usage_metadata.candidates_token_count)

	if not response.function_calls:
		return response.text

	response_candidates = response.candidates
	for candidate in response_candidates:
		messages.append(candidate.content)

	function_responses = []
	for function_call_part in response.function_calls:
		function_call_result = call_function(function_call_part, verbose)
		if(not function_call_result.parts or not function_call_result.parts[0].function_response):
			raise Exception("empty function call result")

		if verbose:
			print(f"-> {function_call_result.parts[0].function_response.response}")
		function_responses.append(function_call_result.parts[0])

	if not function_responses:
		raise Exception("no function responses generated")

	messages.append(
		types.Content(role="user", parts=function_responses)
	)

if __name__ == "__main__":
    main()
