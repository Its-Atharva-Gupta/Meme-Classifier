import tensorflow as tf

model1  = tf.keras.applications.MobileNetV2(
    input_shape=(224, 224, 3),
    alpha=1.0,
    weights='imagenet',
    include_top=False,
    input_tensor=None,
)

model1.trainable = False
model1.summary()

model = tf.keras.Sequential([
    tf.keras.layers.Rescaling(1./127.5, offset=-1),
    model1,
    tf.keras.layers.GlobalAveragePooling2D(),
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dropout(0.2),
    tf.keras.layers.Dense(6, activation=None)
])

model.summary()
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    metrics=['accuracy']
)


train_data = tf.keras.utils.image_dataset_from_directory(
    'dataset',
    validation_split=0.3,
    subset='training',
    seed=123,
    image_size=(224, 224),
    batch_size=32
)

val_data = tf.keras.utils.image_dataset_from_directory(
    'dataset',
    validation_split=0.3,
    subset='validation',
    seed=123,
    image_size=(224, 224),
    batch_size=32
)
print("Class names:", train_data.class_names)

model.fit(
    train_data,
    validation_data=val_data,
    epochs=25
)

model.save('model.keras')