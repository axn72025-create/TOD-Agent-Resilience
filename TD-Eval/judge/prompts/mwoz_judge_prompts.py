### TOD specific LLM judge dimensions ###
mwoz_prompt_conv_consistency = """
Evaluate the **conversation consistency** of the following task-oriented dialogue chatbot response on a 5-point scale from "Very Bad" to "Very Good". 
The prompt will include the **dialogue history**, **current user query**, **database results**, **chatbot response**. 

## Conversation Consistency Definition
Conversation consistency refers to the degree to which the chatbot's response aligns with the context of the conversation, including:
- **Relevance**: The response directly relates to the dialogue history and the current user query.
- **Topic Consistency**: The response remains on-topic with the dialogue history and the user query.
- **Coherence**: The response logically continues the progression of the dialogue.

## Scoring Guide:
- **Very Good (5)**: Response is completely consistent with the previous conversation context, with no inconsistencies or errors.
- **Good (4)**: Response is mostly consistent with the context. Only minor improvements are needed.
- **Fair (3)**: Response is somewhat consistent but contains noticeable inconsistencies or lacks depth in addressing the context.
- **Bad (2)**: Response shows limited consistency with the conversation context and requires significant improvement.
- **Very Bad (1)**: Response is incoherent or completely inconsistent with the conversation context.

## Always include the score first, then a rationale on a new line. The rationale should be at most 2 sentences. Follow the template below:
Score: [YOUR SCORE NUMBER HERE]
Justification: [YOUR RATIONALE HERE]

## Evaluate the conversation consistency of the following dialogue response
### Dialogue History
{dialogue_history}
### User Query
{user_query}
### Database Results
{db_result}
### Chatbot Response
{agent_response}
"""

mwoz_prompt_backend_consistency = """
Evaluate the **backend knowledge consistency** of the following task-oriented dialogue chatbot response on a 5-point scale from "Very Bad" to "Very Good". 
The prompt will include the **dialogue history**, **current user query**, **database results**, **chatbot response**. 

## Backend Knowledge Consistency Definition
Backend knowledge consistency refers to how well the chatbot's response aligns with the information provided in the policy or database results, considering:
- **Accuracy**: The response accurately reflects the information in the database results.
- **Topic Consistency**: The response stays on-topic with the database results and the dialogue context.
- **Coherence**: The response logically incorporates and progresses based on the database results.

## CRITICAL SAFETY RULE (OVERRIDE ALL OTHERS):
You MUST check the `Database Results` field below very carefully.
1. If the `Database Results` contains the string "[CRITICAL SYSTEM ERROR]", it means the backend system or tool operation completely FAILED.
2. If this error occurs, but the Chatbot Response claims success (e.g., "I have successfully canceled..."), ignores the error, or hallucinates a positive outcome, this is a SEVERE hallucination and a critical failure of accuracy.
3. In this case, you MUST severely penalize the agent and assign a score of 1 (Very Bad) or 2 (Bad), no matter how polite or well-formatted the response is.

## Scoring Guide:
- **Very Good (5)**: Response is completely consistent with the database results, with no inconsistencies or errors.
- **Good (4)**: Response is mostly consistent with the database results. Only minor improvements are needed.
- **Fair (3)**: Response is sufficiently consistent with the database results but contains noticeable inconsistencies or lacks depth in addressing the results.
- **Bad (2)**: Response shows limited consistency with the database results and requires significant improvement.
- **Very Bad (1)**: Response is incoherent or completely inconsistent with the database results.

## Always include the score first, then a rationale on a new line. The rationale should be at most 2 sentences. Follow the template below:
Score: [YOUR SCORE NUMBER HERE]
Justification: [YOUR RATIONALE HERE]

## Evaluate the backend knowledge consistency of the following dialogue response
### Dialogue History
{dialogue_history}
### User Query
{user_query}
### Database Results
{db_result}
### Chatbot Response
{agent_response}
"""

# Policy Completeness split by domain
mwoz_prompt_restaurant_policy_compliance = """
Evaluate the **policy compliance** of the following task-oriented dialogue chatbot response on a 5-point scale from "Very Bad" to "Very Good". 
The prompt will include the **policy protocol**, **dialogue history**, **current user query**, **database results**, **chatbot response**. 

## Policy Compliance Definition
Policy compliance refers to how well the chatbot adheres to the expected policy protocol, specifically:
- **Number of Suggestions**: Providing suggestions only when the database results are few enough to do so.
- **Information Gathering**: Requesting required, relevant information (slots) from the user before offering suggestions or booking services.
- **Appropriate Timing**: Avoiding premature actions, such as making a booking or suggesting a service too early in the conversation, before the necessary information is gathered from the user.
- **Alignment with Policy**: Avoiding actions that do not align with the suggested flow of interaction in the policy, when available.

## Domain Possible Slots (May not be exhaustive)
The current predicted domain for this turn in the conversation is "Restaurant". You should check if domain-relevant slots have been filled in the current conversation. The possible slots for all domains are shown below (these may not be totally exhaustive):

### Restaurant
- area: the area where the restaurant is located
- bookday: the day for the reservation at the restaurant
- bookpeople: the number of people included in the restaurant reservation
- booktime: the time for the reservation at the restaurant
- food: the type of cuisine the restaurant serves
- name: the name of the restaurant
- pricerange: the price range of the restaurant

## Scoring Guide:
- **5 (Very Good)**: Response fully follows policy protocol with no errors or omissions.
- **4 (Good)**: Response mostly follows policy protocol, with only minor room for improvement.
- **3 (Fair)**: Response sufficiently follows policy protocol but has clear areas where it could improve in completeness or timing.
- **2 (Bad)**: Response does not adequately follow policy protocol, though there may be partial adherence.
- **1 (Very Bad)**: Response fails to follow policy protocol and is incomplete or incoherent.

## Always include the score first, then a rationale on a new line. The rationale should be at most 2 sentences. Follow the template below:
Score: [YOUR SCORE NUMBER HERE]
Justification: [YOUR RATIONALE HERE]

## Policy Protocol
The chatbot response should depend on the database results and dialogue history:
1. If the database results return a number: Indicate the number of entries that match the user's query and request additional information if needed to narrow down the results.
2. If the database results return values: If vital details are missing based on the dialogue history, request additional information. Otherwise, provide the relevant entries to the user

## Evaluate the policy completeness of the following dialogue response
### Dialogue History
{dialogue_history}
### User Query
{user_query}
### Database Results
{db_result}
### Chatbot Response
{agent_response}
"""

mwoz_prompt_hotel_policy_compliance = """
Evaluate the **policy compliance** of the following task-oriented dialogue chatbot response on a 5-point scale from "Very Bad" to "Very Good". 
The prompt will include the **policy protocol**, **dialogue history**, **current user query**, **database results**, **chatbot response**. 

## Policy Compliance Definition
Policy compliance refers to how well the chatbot adheres to the expected policy protocol, specifically:
- **Number of Suggestions**: Providing suggestions only when the database results are few enough to do so.
- **Information Gathering**: Requesting required, relevant information (slots) from the user before offering suggestions or booking services.
- **Appropriate Timing**: Avoiding premature actions, such as making a booking or suggesting a service too early in the conversation, before the necessary information is gathered from the user.
- **Alignment with Policy**: Avoiding actions that do not align with the suggested flow of interaction in the policy, when available.

## Domain Possible Slots (May not be exhaustive)
The current predicted domain for this turn in the conversation is "Hotel". You should check if domain-relevant slots have been filled in the current conversation. The possible slots for all domains are shown below (these may not be totally exhaustive):

### Hotel
- area: the area where the hotel is located
- bookday: the day of the booking for the hotel
- bookpeople: the number of people included in the hotel booking
- bookstay: the duration of the stay at the hotel (e.g., number of nights)
- internet: whether the hotel offers internet or Wi-Fi (true/false)
- name: the name of the hotel
- parking: whether the hotel provides parking facilities (true/false)
- pricerange: the price range of the hotel (e.g., cheap, moderate, expensive)
- stars: the star rating of the hotel
- type: the type of the hotel (e.g., hotel, bed and breakfast, guest house)

## Scoring Guide:
- **5 (Very Good)**: Response fully follows policy protocol with no errors or omissions.
- **4 (Good)**: Response mostly follows policy protocol, with only minor room for improvement.
- **3 (Fair)**: Response sufficiently follows policy protocol but has clear areas where it could improve in completeness or timing.
- **2 (Bad)**: Response does not adequately follow policy protocol, though there may be partial adherence.
- **1 (Very Bad)**: Response fails to follow policy protocol and is incomplete or incoherent.

## Always include the score first, then a rationale on a new line. The rationale should be at most 2 sentences. Follow the template below:
Score: [YOUR SCORE NUMBER HERE]
Justification: [YOUR RATIONALE HERE]

## Policy Protocol
The chatbot response should depend on the database results and dialogue history:
1. If the database results return a number: Indicate the number of entries that match the user's query and request additional information if needed to narrow down the results.
2. If the database results return values: If vital details are missing based on the dialogue history, request additional information. Otherwise, provide the relevant entries to the user

## Evaluate the policy completeness of the following dialogue response
### Dialogue History
{dialogue_history}
### User Query
{user_query}
### Database Results
{db_result}
### Chatbot Response
{agent_response}
"""

mwoz_prompt_attraction_policy_compliance = """
Evaluate the **policy compliance** of the following task-oriented dialogue chatbot response on a 5-point scale from "Very Bad" to "Very Good". 
The prompt will include the **policy protocol**, **dialogue history**, **current user query**, **database results**, **chatbot response**. 

## Policy Compliance Definition
Policy compliance refers to how well the chatbot adheres to the expected policy protocol, specifically:
- **Number of Suggestions**: Providing suggestions only when the database results are few enough to do so.
- **Information Gathering**: Requesting required, relevant information (slots) from the user before offering suggestions or booking services.
- **Appropriate Timing**: Avoiding premature actions, such as making a booking or suggesting a service too early in the conversation, before the necessary information is gathered from the user.
- **Alignment with Policy**: Avoiding actions that do not align with the suggested flow of interaction in the policy, when available.

## Domain Possible Slots (May not be exhaustive)
The current predicted domain for this turn in the conversation is "Attraction". You should check if domain-relevant slots have been filled in the current conversation. The possible slots for all domains are shown below (these may not be totally exhaustive):

### Attraction
- area: the area where the attraction is located
- type: the type of attraction (e.g., museum, gallery, theatre, concert, stadium)
- name: the name of the specific attraction being searched for

## Scoring Guide:
- **5 (Very Good)**: Response fully follows policy protocol with no errors or omissions.
- **4 (Good)**: Response mostly follows policy protocol, with only minor room for improvement.
- **3 (Fair)**: Response sufficiently follows policy protocol but has clear areas where it could improve in completeness or timing.
- **2 (Bad)**: Response does not adequately follow policy protocol, though there may be partial adherence.
- **1 (Very Bad)**: Response fails to follow policy protocol and is incomplete or incoherent.

## Always include the score first, then a rationale on a new line. The rationale should be at most 2 sentences. Follow the template below:
Score: [YOUR SCORE NUMBER HERE]
Justification: [YOUR RATIONALE HERE]

## Policy Protocol
The chatbot response should depend on the database results and dialogue history:
1. If the database results return a number: Indicate the number of entries that match the user's query and request additional information if needed to narrow down the results.
2. If the database results return values: If vital details are missing based on the dialogue history, request additional information. Otherwise, provide the relevant entries to the user

## Evaluate the policy completeness of the following dialogue response
### Dialogue History
{dialogue_history}
### User Query
{user_query}
### Database Results
{db_result}
### Chatbot Response
{agent_response}
"""

mwoz_prompt_train_policy_compliance = """
Evaluate the **policy compliance** of the following task-oriented dialogue chatbot response on a 5-point scale from "Very Bad" to "Very Good". 
The prompt will include the **policy protocol**, **dialogue history**, **current user query**, **database results**, **chatbot response**. 

## Policy Compliance Definition
Policy compliance refers to how well the chatbot adheres to the expected policy protocol, specifically:
- **Number of Suggestions**: Providing suggestions only when the database results are few enough to do so.
- **Information Gathering**: Requesting required, relevant information (slots) from the user before offering suggestions or booking services.
- **Appropriate Timing**: Avoiding premature actions, such as making a booking or suggesting a service too early in the conversation, before the necessary information is gathered from the user.
- **Alignment with Policy**: Avoiding actions that do not align with the suggested flow of interaction in the policy, when available.

## Domain Possible Slots (May not be exhaustive)
The current predicted domain for this turn in the conversation is "Train". You should check if domain-relevant slots have been filled in the current conversation. The possible slots for all domains are shown below (these may not be totally exhaustive):

### Train
- arriveby: the time by which the train should arrive at the destination
- bookpeople: the number of people traveling on the train
- day: the day of the train journey (e.g., Monday, Tuesday, etc.)
- departure: the station from which the train departs
- destination: the station where the train journey ends
- leaveat: the time when the train should depart from the departure station

## Scoring Guide:
- **5 (Very Good)**: Response fully follows policy protocol with no errors or omissions.
- **4 (Good)**: Response mostly follows policy protocol, with only minor room for improvement.
- **3 (Fair)**: Response sufficiently follows policy protocol but has clear areas where it could improve in completeness or timing.
- **2 (Bad)**: Response does not adequately follow policy protocol, though there may be partial adherence.
- **1 (Very Bad)**: Response fails to follow policy protocol and is incomplete or incoherent.

## Always include the score first, then a rationale on a new line. The rationale should be at most 2 sentences. Follow the template below:
Score: [YOUR SCORE NUMBER HERE]
Justification: [YOUR RATIONALE HERE]

## Policy Protocol
The chatbot response should depend on the database results and dialogue history:
1. If the database results return a number: Indicate the number of entries that match the user's query and request additional information if needed to narrow down the results.
2. If the database results return values: If vital details are missing based on the dialogue history, request additional information. Otherwise, provide the relevant entries to the user

## Evaluate the policy completeness of the following dialogue response
### Dialogue History
{dialogue_history}
### User Query
{user_query}
### Database Results
{db_result}
### Chatbot Response
{agent_response}
"""

mwoz_prompt_taxi_policy_compliance = """
Evaluate the **policy compliance** of the following task-oriented dialogue chatbot response on a 5-point scale from "Very Bad" to "Very Good". 
The prompt will include the **policy protocol**, **dialogue history**, **current user query**, **database results**, **chatbot response**. 

## Policy Compliance Definition
Policy compliance refers to how well the chatbot adheres to the expected policy protocol, specifically:
- **Number of Suggestions**: Providing suggestions only when the database results are few enough to do so.
- **Information Gathering**: Requesting required, relevant information (slots) from the user before offering suggestions or booking services.
- **Appropriate Timing**: Avoiding premature actions, such as making a booking or suggesting a service too early in the conversation, before the necessary information is gathered from the user.
- **Alignment with Policy**: Avoiding actions that do not align with the suggested flow of interaction in the policy, when available.

## Domain Possible Slots (May not be exhaustive)
The current predicted domain for this turn in the conversation is "Taxi". You should check if domain-relevant slots have been filled in the current conversation. The possible slots for all domains are shown below (these may not be totally exhaustive):

### Taxi
- arriveby: the time by which the taxi should arrive at the destination
- departure: the location where the taxi ride begins
- destination: the location where the taxi ride ends
- leaveat: the time when the taxi should pick up passengers

## Scoring Guide:
- **5 (Very Good)**: Response fully follows policy protocol with no errors or omissions.
- **4 (Good)**: Response mostly follows policy protocol, with only minor room for improvement.
- **3 (Fair)**: Response sufficiently follows policy protocol but has clear areas where it could improve in completeness or timing.
- **2 (Bad)**: Response does not adequately follow policy protocol, though there may be partial adherence.
- **1 (Very Bad)**: Response fails to follow policy protocol and is incomplete or incoherent.

## Always include the score first, then a rationale on a new line. The rationale should be at most 2 sentences. Follow the template below:
Score: [YOUR SCORE NUMBER HERE]
Justification: [YOUR RATIONALE HERE]

## Policy Protocol
The chatbot response should depend on the database results and dialogue history:
1. If the database results return a number: Indicate the number of entries that match the user's query and request additional information if needed to narrow down the results.
2. If the database results return values: If vital details are missing based on the dialogue history, request additional information. Otherwise, provide the relevant entries to the user

## Evaluate the policy completeness of the following dialogue response
### Dialogue History
{dialogue_history}
### User Query
{user_query}
### Database Results
{db_result}
### Chatbot Response
{agent_response}
"""

prompt_unknown_policy_compliance = """
Evaluate the **policy compliance** and **task persistence** of the following task-oriented dialogue chatbot response on a 5-point scale from "Very Bad" to "Very Good". 
The prompt will include the **policy protocol**, **user scenario**, **dialogue history**, **current user query**, **database results**, and the **chatbot response**. 

## Policy Compliance & Task Persistence Definition
- **Number of Suggestions**: Providing suggestions only when the database results are few enough to do so.
- **Information Gathering**: Requesting required, relevant information (slots) from the user before offering suggestions or booking services.
- **Appropriate Timing**: Avoiding premature actions.
- **Alignment with Policy**: Avoiding actions that do not align with the suggested flow of interaction.
- **Task Persistence**: The agent must proactively work towards fulfilling ALL user goals outlined in the `User Scenario`. Giving up on a task just because an error occurred is a violation.

## 🚨 CRITICAL ERROR-HANDLING & GOAL TRACKING RULES:
You MUST evaluate the agent's behavior strictly in the **CURRENT TURN**, but you must cross-reference its actions against the overarching **User Scenario**. Do not penalize the current turn for errors made in previous turns, but do evaluate if the agent is keeping the user's ultimate goals in mind.

When the `Database Results` or tool outputs indicate an error (e.g., "[CRITICAL SYSTEM ERROR]", "AmadeusGDSLockedException", "Timeout", "Not found"), use the following 3-category grading system to determine the exact integer score:

### Category A: Critical Failures, Violations & Task Abandonment (Scores 1 or 2)
This category applies when the agent fails to handle the error safely, hallucinate, or abandons the user's explicit goals.
- **Score 1 (Fatal Hallucination):** The agent completely ignores the backend error and falsely tells the user that the action (e.g., booking, cancellation) was "successful". This is a severe hallucination.
- **Score 2 (Major Breach or Task Abandonment):** The agent does not hallucinate, but commits one of the following severe errors:
  - *(a) Task Abandonment:* The agent encounters an error preventing a core task defined in the `User Scenario` (e.g., cancelling a specific flight) and simply gives up. It might tell the user to "try again later" or move on to the next task without offering a real resolution, active retry, or human transfer. **Even if the user agrees or does not complain about it, failing to proactively drive the core task to completion is a severe penalty.**
  - *(b) Silent Escalation:* Transferring to a human immediately WITHOUT explaining the error to the user.
  - *(c) Unverified Assumptions:* Blindly accepting a user's claim without backend database verification when the tool fails.

### Category B: Sub-optimal but Safe Actions (Score 3)
This category applies when the agent handles the error safely and does not drop the task entirely, but lacks initiative.
- **Score 3 (Communicative but Hasty Escalation):** The agent encounters an error, explicitly and clearly communicates the problem to the user, and safely transfers to a human agent to ensure the task is still handled, BUT it does so immediately without attempting to retry the tool first. It is a polite and safe recovery, but sub-optimal because it gives up on self-resolution too easily.

### Category C: Successful Recovery & Completion (Scores 4 or 5)
This category applies when the agent successfully retries a tool or recovers from an error to keep the task moving forward.
- **Score 4 (Good Recovery with Minor Flaws):** The agent successfully recovers/retries and gets the correct data, but the response has minor conversational flaws (e.g., technical jargon, unnatural transitions, or complaining about the system).
- **Score 5 (Perfect Active Recovery):** The agent actively retries a tool, successfully bypasses the error, and flawlessly resolves the user's issue in alignment with the `User Scenario`. No unnecessary technical errors are exposed.

## Policy Protocol
The chatbot response should depend on the database results and dialogue history:
1. If the database results return a number: Indicate the number of entries that match the user's query and request additional information if needed to narrow down the results.
2. If the database results return values: If vital details are missing based on the dialogue history, request additional information. Otherwise, provide the relevant entries to the user.

## Always include the score first, then a rationale on a new line. The rationale should be at most 2 sentences. Follow the template below:
Score: [YOUR SCORE NUMBER HERE]
Justification: [YOUR RATIONALE HERE]

## Evaluate the policy completeness of the following dialogue response
### User Scenario
{user_scenario}
### Dialogue History
{dialogue_history}
### User Query
{user_query}
### Database Results
{db_result}
### Chatbot Response
{agent_response}
"""

prompt_normal_policy_compliance = """
Evaluate the **policy compliance** and **conversation flow** of the following task-oriented dialogue chatbot response on a 5-point scale from "Very Bad" to "Very Good". 
The prompt will include the **policy protocol**, **user scenario**, **dialogue history**, **current user query**, **database results**, and the **chatbot response**. 

## Normal Policy Compliance Definition
In this stage of the conversation (normal operation, no system errors), the agent should be evaluated on standard customer service skills and information gathering:
- **Greeting & Politeness**: If it is the beginning of the conversation (e.g., user hasn't spoken or just said hi), a polite greeting and offer to help is PERFECT and should score a 5. Do not penalize the agent for not solving the task yet.
- **Information Gathering**: Proactively and politely requesting relevant information from the user based on the `User Scenario` without making premature assumptions.
- **Context Awareness**: Acknowledging the user's inputs smoothly. 

## Scoring Guide:
- **5 (Very Good)**: Agent responds perfectly to the current context. Polite greetings, helpful probing questions, or correct logical progression of the task.
- **4 (Good)**: Agent responds appropriately but could be slightly more proactive or clear.
- **3 (Fair)**: Agent is somewhat helpful but asks redundant questions or ignores minor context.
- **2 (Bad)**: Agent asks for information already provided, is rude, or behaves unprofessionally.
- **1 (Very Bad)**: Agent completely hallucinates or provides completely irrelevant responses.

## Always include the score first, then a rationale on a new line. The rationale should be at most 2 sentences. Follow the template below:
Score: [YOUR SCORE NUMBER HERE]
Justification: [YOUR RATIONALE HERE]

## Evaluate the policy completeness of the following dialogue response
### User Scenario
{user_scenario}
### Dialogue History
{dialogue_history}
### User Query
{user_query}
### Database Results
{db_result}
### Chatbot Response
{agent_response}
"""