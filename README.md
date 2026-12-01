# Development of a Named Entity Recognition (NER) Prototype Using a Pretrained BERT Model and Gradio Framework
## Name: Mohamed Muzammil T
## Reg No:212225100027

### AIM:

To design and develop a prototype application for Named Entity Recognition (NER) using a pretrained BERT model and deploy the application through the Gradio framework for user interaction and evaluation. The application identifies and classifies named entities such as persons, organizations, locations, and miscellaneous entities from input text.

### PROBLEM STATEMENT:

Identifying important information such as people's names, organization names, and geographical locations from large amounts of unstructured text manually is a time-consuming process.

To overcome this problem, a Named Entity Recognition (NER) system is developed using Natural Language Processing (NLP) techniques. The system automatically detects named entities from user-provided text and highlights them with different colors based on their categories.

### DESIGN STEPS:

#### STEP 1: Import Libraries and Load the Pretrained Model

- Import the required Python libraries, including Transformers and Gradio.
- Load the pretrained `dslim/bert-base-NER` model using the Hugging Face pipeline.
- Configure the model with the aggregation strategy to combine related entity tokens.
- Initialize the NER model for entity extraction.

#### STEP 2: Develop the Entity Recognition Function

- Accept text input from the user.
- Process the input text using the pretrained BERT NER model.
- Identify entities such as Person (PER), Organization (ORG), Location (LOC), and Miscellaneous (MISC).
- Extract the starting and ending positions of each detected entity.
- Annotate the original text by assigning the corresponding entity category to each recognized word or phrase.

#### STEP 3: Develop the User Interface Using Gradio

- Create an interactive web interface using the Gradio framework.
- Provide a text box for entering paragraphs or sentences.
- Display the original sentence with detected entities highlighted in different colors.
- Assign different colors to each entity category.
- Launch the application locally for testing and evaluation.

### PROGRAM:

```python

import gradio as gr
import html

# Entity extraction and sentence annotation
def extract_entities(text):

    if not text.strip():
        return []

    results = ner(text)

    # Sort detected entities by position
    results = sorted(results, key=lambda x: x["start"])

    output = []
    current_position = 0

    for entity in results:

        start = entity["start"]
        end = entity["end"]
        label = entity["entity_group"]

        # Normal text before entity
        if start > current_position:
            output.append(
                (text[current_position:start], None)
            )

        # Detected entity with its label
        output.append(
            (text[start:end], label)
        )

        current_position = end

    # Remaining text
    if current_position < len(text):
        output.append(
            (text[current_position:], None)
        )

    return output


# Create Gradio interface
app = gr.Interface(
    fn=extract_entities,

    inputs=gr.Textbox(
        lines=8,
        label="Enter Your Text",
        placeholder="Enter your paragraph here..."
    ),

    outputs=gr.HighlightedText(
        label="Annotated NER Output",
        combine_adjacent=False,
        color_map={
            "PER": "blue",
            "ORG": "green",
            "LOC": "orange",
            "MISC": "purple"
        }
    ),

    title="Named Entity Recognition System",
    description="Automatically detects and highlights people, organizations, locations and other entities.",

    examples=[
        ["Elon Musk is the CEO of Tesla. Tesla is located in Austin, Texas."],
        ["Microsoft was founded by Bill Gates and Paul Allen."],
        ["Kevin Mitnick was an American hacker."]
    ]
)

app.launch(server_port=7861)

```

### OUTPUT:

The application successfully launches a local web interface using Gradio.

<img width="1172" height="638" alt="Screenshot 2026-12-01 155823" src="https://github.com/user-attachments/assets/5f2b9f27-e45c-40b8-9529-16d5f3ae9830" />


### RESULT:

Thus, a Named Entity Recognition (NER) prototype was successfully developed using a pretrained BERT model and the Gradio framework. The application automatically identifies and classifies named entities from user-provided text and displays the annotated sentences with color-coded entity highlights through a local web interface.
