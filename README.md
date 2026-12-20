# From-Data-to-Deployment-My-Journey-with-AWS-Image-Classification

## System flow

```mermaid
flowchart LR
    A[1. Upload a new image to S3 bucket raj-imagestorage] --> B[2. S3 event notification fires]
    B --> C[3. lambda_handler in lambda_function.py starts]
    C --> D[4. Read bucket and image_key from the S3 event]
    D --> E[5. s3.get_object loads the image bytes]
    E --> F[6. runtime.invoke_endpoint sends the image to SageMaker]
    F --> G[7. Endpoint image-classification-2024-10-13-21-46-17-001 scores cat and dog]
    G --> H[8. Pick the class with the highest score]
    H --> I{9. Is the top class 0 or 1?}
    I -->|0| J[predicted_label = cat]
    I -->|1| K[predicted_label = dog]
    J --> L[10. Return prediction in the Lambda response]
    K --> L
```

## Implementation flow

```mermaid
flowchart LR
    S1[1. Prepare cat and dog images in data/train and data/validation] --> S2[2. Write labels in train.lst and validation.lst]
    S2 --> S3[3. Upload train and validation data to S3]
    S3 --> S4[4. Train with SageMaker image-classification in code.py]
    S4 --> S5[5. Save the trained model to s3://raj-imagestorage/output]
    S5 --> S6[6. Deploy the model to a SageMaker endpoint]
    S6 --> S7[7. Test one image with download_and_preprocess_image]
    S7 --> S8[8. Create lambda_function.py to call the endpoint]
    S8 --> S9[9. Trigger Lambda from S3 uploads]
```

## File flow

```mermaid
flowchart LR
    DATA[data/train and data/validation] -->|1. local images| LST[train.lst and validation.lst]
    LST -->|2. labels 0=cat, 1=dog| S3[S3 raj-imagestorage]
    DATA -->|3. upload images| S3

    CODE[code.py] -->|4. TrainingInput paths| S3
    S3 -->|5. train, train_lst, validation, validation_lst| SM[SageMaker training job]
    CODE -->|6. image_classifier.fit| SM
    SM -->|7. model artifacts| OUT[s3://raj-imagestorage/output]
    OUT --> SM

    CODE -->|8. image_classifier.deploy| EP[SageMaker endpoint]
    TEST[s3://raj-imagestorage/test/test1.jpeg] -->|9. download_and_preprocess_image| CODE
    CODE -->|10. predictor.predict| EP
    EP -->|11. scores such as 0.0, 1.0| CODE
    CODE -->|12. class_labels| PRED[cat or dog]

    UP[New image upload] -->|13. S3 event| LAM[lambda_function.py]
    LAM -->|14. s3.get_object| S3
    S3 -->|15. image bytes| LAM
    LAM -->|16. invoke_endpoint| EP
    EP -->|17. class scores| LAM
    LAM -->|18. prediction| OUT2[Lambda response]
```

AWS Image Classification Project:
This project utilizes AWS SageMaker and AWS Lambda to automate image classification in real-time. The workflow includes data preparation, model training, deployment, and automated inference. The entire process is triggered by S3 events, allowing for efficient and automated image classification whenever new images are uploaded to a specified S3 bucket.

Project Overview:
The primary goal of this project is to classify images using AWS's machine learning and serverless infrastructure. By leveraging SageMaker's built-in image classification algorithm and Lambda functions, this solution enables real-time predictions with minimal manual intervention.

Architecture:
1.	Data Preparation on Amazon S3:
	Images are stored in S3, divided into training and validation sets.
.lst files are generated to label images, ensuring accurate model training.
2.	Model Training with SageMaker:
The SageMaker image classification algorithm is used to train the model.
Key hyperparameters include:
	num_layers: The number of layers in the model.
	epochs: The number of training iterations.
	mini_batch_size: The size of data batches for training.
The trained model is stored in S3 for deployment.
3.	Model Deployment and Inference with AWS Lambda:
The model is deployed to a SageMaker endpoint.
A Lambda function invokes the SageMaker endpoint for real-time predictions.
4.	Automation Using S3 Events:
S3 events are configured to trigger the Lambda function whenever a new image is uploaded, automating the classification process.

Requirements:
To run this project, ensure you have the following prerequisites:
•	AWS Account with permissions to access SageMaker, Lambda, and S3 services.
•	AWS CLI installed and configured.
•	Boto3 Python SDK for AWS.

Setup and Execution:
1.	Data Preparation:
Upload your images to an S3 bucket, organizing them into training and validation folders.Generate .lst files for labeling. You can use SageMaker's tools or custom scripts for this step.
2.	Model Training:
Create a SageMaker training job, selecting the built-in image classification algorithm.
Set your hyperparameters and initiate training.
Monitor the training process and adjust hyperparameters as needed.
3.	Model Deployment:
Deploy the trained model to a SageMaker endpoint.
Test the endpoint using sample images to ensure accurate predictions.
4.	Lambda Integration:
Create a Lambda function that invokes the SageMaker endpoint for inference.
Configure the function to receive image data from S3 and process predictions.
5.	Automate with S3 Events:
Set up an event notification on the S3 bucket to trigger the Lambda function on image uploads.
Confirm automation by uploading test images and reviewing classification results.

Key Insights:
•	Data Structuring: Proper data organization and labeling upfront save time during training and validation.
•	Hyperparameter Tuning: Adjusting parameters such as num_layers, epochs, and mini_batch_size can greatly impact model accuracy.
•	Seamless Integration: AWS Lambda functions streamline integration between services and enable real-time automation.
•	Event-Driven Processing: Using S3 events reduces the need for manual intervention, allowing for scalable and real-time image classification.

Conclusion:
This project showcases how to leverage AWS's powerful ML and serverless tools for efficient, automated image classification. The setup can be extended or modified to support various classification tasks and image data types, making it a versatile solution for many applications
