import mujoco
import numpy as np
import pytest

from tasks.common import force_on_geom, contact_point_velocity


def test_world_contact_force_balances_gravity_and_is_equal_opposite():
    model = mujoco.MjModel.from_xml_string('''<mujoco>
      <option timestep="0.001"/>
      <worldbody><geom name="floor" type="plane" size="2 2 .1"/>
        <body pos="0 0 .1"><freejoint/>
          <geom name="box" type="box" size=".1 .1 .1" mass=".25"/>
        </body>
      </worldbody></mujoco>''')
    data = mujoco.MjData(model)
    for _ in range(500):
        mujoco.mj_step(model, data)
    box = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, 'box')
    total = np.zeros(3)
    for i, contact in enumerate(data.contact):
        local = np.zeros(6)
        mujoco.mj_contactForce(model, data, i, local)
        force = force_on_geom(contact, local, box)
        other = contact.geom1 if contact.geom2 == box else contact.geom2
        assert np.allclose(force, -force_on_geom(contact, local, other))
        total += force
    assert total[2] == pytest.approx(.25 * 9.81, rel=.01)
    assert np.linalg.norm(total[:2]) < 1e-6


def test_contact_point_velocity_includes_rotation_at_an_offset_point():
    model = mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
      <body pos="0 0 2"><freejoint/><geom name="g" type="box" pos=".2 0 0" size=".1 .1 .1"/></body>
      </worldbody></mujoco>''')
    data = mujoco.MjData(model)
    data.qvel[:] = [1., 2., 3., .4, -.2, 1.5]
    mujoco.mj_forward(model, data)
    gid = model.geom('g').id
    point = data.geom_xpos[gid] + [.03, .07, -.02]
    jac = np.zeros((3, model.nv))
    mujoco.mj_jac(model, data, jac, None, point, model.geom_bodyid[gid])
    assert contact_point_velocity(model, data, gid, point) == pytest.approx(jac @ data.qvel)
