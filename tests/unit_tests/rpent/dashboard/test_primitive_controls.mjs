import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

import {
  analyzePrimitiveSchema,
  readPrimitiveArguments,
} from "../../../../rpent/dashboard/static/primitive_controls.js";

const schemas = JSON.parse(readFileSync(
  new URL("../../robots/fixtures/robotwin_motion_schemas.json", import.meta.url), "utf8",
));

function fieldsFor(primitive) {
  const { supported, fields, reason } = analyzePrimitiveSchema(primitive);
  assert.ok(supported, reason);
  return fields;
}

function read(fields, values) {
  const wrappers = Object.entries(values).map(([field, value]) => ({
    dataset: { field },
    classList: { add() {}, remove() {} },
    querySelectorAll: () => [value].flat().map(value => ({ value, focus() {} })),
  }));
  return readPrimitiveArguments({ querySelectorAll: () => wrappers }, fields, {
    invalidField: name => `invalid ${name}`,
  });
}

test("RoboTwin controls keep the optional arm selector and omit blank inputs", () => {
  for (const primitive of [schemas.set_gripper, schemas.move_delta]) {
    const fields = fieldsFor(primitive);
    const arm = fields.find(field => field.name === "arm");
    assert.equal(arm.type, "string");
    assert.deepEqual(arm.schema.enum, ["left", "right"]);
    assert.deepEqual(read(fields, { arm: "", gripper: "0" }), { gripper: 0 });
  }
  const fields = fieldsFor(schemas.set_gripper);
  assert.deepEqual(read(fields, { arm: "left", val: "0" }), { arm: "left", val: 0 });
});

test("move_delta accepts signed numbers and only the declared string literal", () => {
  const fields = fieldsFor(schemas.move_delta);
  for (const gripper of [-1, 0.5, 1, "hold"]) {
    assert.deepEqual(read(fields, { gripper: String(gripper) }), { gripper });
  }
  for (const gripper of ["-1.1", "1.1", "open"]) {
    assert.throws(() => read(fields, { gripper }), /invalid gripper/);
  }
});

test("motion tolerances must be strictly positive", () => {
  const fields = fieldsFor(schemas.move_delta);
  for (const name of ["tol", "ori_tol"]) {
    for (const value of ["0", "-0.01"]) {
      assert.throws(() => read(fields, { [name]: value }), new RegExp(`invalid ${name}`));
    }
  }
  const args = { rotation_vector_world: ["0", "0", "0.1"], tol: "0.003", ori_tol: "0.01" };
  assert.deepEqual(read(fields, args), {
    rotation_vector_world: [0, 0, 0.1], tol: 0.003, ori_tol: 0.01,
  });
});

test("plain number/string unions still accept free text and objects stay unsupported", () => {
  const analyze = value => analyzePrimitiveSchema({
    input_schema: { type: "object", properties: { value } },
  });
  const { fields } = analyze({ type: ["number", "string"] });
  assert.deepEqual(read(fields, { value: "open" }), { value: "open" });
  assert.equal(analyze({ anyOf: [{ type: "object" }, { type: "null" }] }).supported, false);
});
